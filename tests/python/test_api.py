import numpy as np
import pytest

import fec_bench as fb


def test_field_elements() -> None:
    field = fb.GaloisField(8, 0x11D)
    alpha = field.alpha
    assert (alpha**8).value == 0x1D
    assert alpha**-1 * alpha == field(1)
    assert (field(7) / field(9)) * field(9) == field(7)
    assert field(5) + field(5) == field(0)
    assert field(29).log() == 8
    assert str((alpha**3).minimal_polynomial()) == "x^8 + x^6 + x^5 + x^4 + x^2 + x + 1"
    assert field == fb.GaloisField(8)
    assert field != fb.GaloisField(8, 0x12B)
    with pytest.raises(ValueError, match="not an element of"):
        field(256)
    with pytest.raises(ValueError, match="not an element of"):
        field(-1)
    with pytest.raises(ValueError, match="different fields"):
        field(1) + fb.GaloisField(4)(1)
    with pytest.raises(ValueError, match="zero has no inverse"):
        field(0).inv()
    with pytest.raises(TypeError, match="expected integers"):
        field.mul(1.5, 2)


def test_shapes_and_types() -> None:
    code = fb.BCHCode(15, 2)
    # Multiples of g(x) = x^8 + x^7 + x^6 + x^4 + 1: g, (x + 1) g, and their sum x g.
    messages = np.array([[0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1, 1]])
    parity = [[1, 1, 0, 1, 0, 0, 0, 1], [0, 1, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 0, 0, 1, 0]]
    words = np.hstack([messages, parity])
    one = code.encode(messages[1])
    assert one.dtype == np.uint8
    np.testing.assert_array_equal(one, words[1])
    batch = code.encode(messages.astype(bool))
    assert batch.dtype == np.uint8
    np.testing.assert_array_equal(batch, words)
    result = code.decode(batch)
    np.testing.assert_array_equal(result.message, messages)
    np.testing.assert_array_equal(result.codeword, words)
    assert result.corrected.tolist() == [0, 0, 0]
    assert result.success.tolist() == [True, True, True]
    single = code.decode(one)
    assert single.success is True
    assert single.corrected == 0
    np.testing.assert_array_equal(single.message, messages[1])
    np.testing.assert_array_equal(single.codeword, words[1])
    assert code.encode(np.zeros((0, 7), dtype=int)).shape == (0, 15)
    wide = fb.ShortenedCode(fb.ReedSolomonCode(1023, 993, first_root=0), 479)
    assert wide.encode(np.full(514, 1023)).dtype == np.uint16
    for bad in (np.ones(6, dtype=int), np.ones((2, 2, 7), dtype=int)):
        with pytest.raises(ValueError, match="expected shape"):
            code.encode(bad)
    for bad in (np.full(7, 2), np.full(7, -1)):
        with pytest.raises(ValueError, match="symbol"):
            code.encode(bad)
    with pytest.raises(TypeError, match="expected an array of integers"):
        code.encode(np.ones(7))


def test_syndrome_of_the_decoded_word() -> None:
    code = fb.ExtendedCode(fb.HammingCode(3))
    word = code.encode([1, 0, 1, 1])
    received = np.array([word, word, word])
    received[1, 0] ^= 1  # corrected
    received[2, :2] ^= 1  # one error too many: detected, not corrected
    result = code.decode(received)
    assert result.success.tolist() == [True, True, False]
    assert result.corrected.tolist() == [0, 1, 0]
    # The failed frame comes back as it was received.
    np.testing.assert_array_equal(result.codeword, [word, word, received[2]])
    np.testing.assert_array_equal(result.message, [word[:4], word[:4], received[2, :4]])
    assert result.syndrome.shape == (3, 4)
    assert not result.syndrome[:2].any()
    assert np.array_equal(result.syndrome[2], code.syndrome(received[2]))
    assert result.syndrome[2].any()

    # Three errors lead to another codeword, whose syndrome is also zero.
    received[0, :3] ^= 1
    wrong = code.decode(received[0])
    assert not np.array_equal(wrong.message, [1, 0, 1, 1])
    assert wrong.success
    assert wrong.syndrome.shape == (4,)
    assert not wrong.syndrome.any()


def test_codes_from_polynomials_and_matrices() -> None:
    cyclic = fb.CyclicCode(7, 0b1011)
    assert cyclic.generator_poly == fb.GFPoly.from_int(0b1011)
    assert np.array_equal(
        np.array(cyclic.generator_matrix), np.array(fb.HammingCode(3).generator_matrix)
    )
    raw = fb.CyclicCode.generator_matrix_from_poly(7, 0b1011, systematic=False)
    assert np.array_equal(raw.to_numpy()[-1], [0, 0, 0, 1, 0, 1, 1])
    assert (raw @ cyclic.parity_check_matrix.transpose()).is_zero()

    from_g = fb.LinearBlockCode(raw)
    message = np.array([1, 0, 1, 1])
    word = from_g.encode(message)
    word[2] ^= 1
    assert np.array_equal(from_g.decode(word).message, message)
    from_h = fb.LinearBlockCode.from_parity_check(np.array(cyclic.parity_check_matrix))
    assert from_h.generator_matrix == cyclic.generator_matrix
    assert fb.BCHCode.from_generator_poly(15, 0b111010001).correctable_errors == 2


def test_wrappers_keep_their_base_alive() -> None:
    code = fb.ExtendedCode(fb.ShortenedCode(fb.BCHCode(63, 2), 10))
    assert (code.codeword_length, code.message_length) == (54, 41)
    message = np.random.default_rng(0).integers(0, 2, code.message_length)
    word = code.encode(message)
    word[[3, 40]] ^= 1
    assert np.array_equal(code.decode(word).message, message)


def test_link_chain_by_hand() -> None:
    rng = np.random.default_rng(4)
    code, qam = fb.ReedSolomonCode(15, 11), fb.QAM16()
    message = rng.integers(0, 16, (200, 11))
    bits = fb.symbols_to_bits(code.encode(message), 4)
    assert bits.shape == (200, 60)
    channel = fb.AwgnChannel(16.0, seed=1)
    received = channel.transmit(qam.modulate(bits.ravel()))
    llr = qam.demodulate_llr(received, channel.noise_variance, fb.LlrMethod.MAX_LOG).reshape(
        200, 60
    )
    hard = qam.demodulate_hard(received).reshape(200, 60)
    assert np.array_equal(llr < 0, hard)
    assert 0 < np.sum(hard != bits) < 200
    from_llr = code.decode_llr(llr)
    from_hard = code.decode(fb.bits_to_symbols(hard, 4))
    for attribute in ("message", "codeword", "corrected", "success", "syndrome"):
        np.testing.assert_array_equal(getattr(from_llr, attribute), getattr(from_hard, attribute))
    assert np.mean(np.all(from_llr.message == message, axis=1)) > 0.95
