import numpy as np
import pytest

import fec_bench as fb


def test_field_elements():
    gf = fb.GaloisField(8, 0x11D)
    a = gf.alpha
    assert (a**8).value == 0x1D
    assert a**-1 * a == gf(1)
    assert (gf(7) / gf(9)) * gf(9) == gf(7)
    assert gf(5) + gf(5) == gf(0)
    assert gf(29).log() == 8
    assert str((a**3).minimal_polynomial()) == "x^8 + x^6 + x^5 + x^4 + x^2 + x + 1"
    assert gf == fb.GaloisField(8) and gf != fb.GaloisField(8, 0x12B)
    with pytest.raises(ValueError):
        gf(256)
    with pytest.raises(ValueError):
        gf(-1)
    with pytest.raises(ValueError):
        gf(1) + fb.GaloisField(4)(1)
    with pytest.raises(ValueError):
        gf(0).inv()
    with pytest.raises(TypeError):
        gf.mul(1.5, 2)


def test_shapes_and_types():
    code = fb.BCHCode(15, 2)
    one = code.encode(np.ones(7, dtype=int))
    assert one.shape == (15,) and one.dtype == np.uint8
    batch = code.encode(np.ones((3, 7), dtype=bool))
    assert batch.shape == (3, 15)
    result = code.decode(batch)
    assert result.message.shape == (3, 7)
    assert result.corrected.shape == result.success.shape == (3,)
    single = code.decode(one)
    assert single.success is True and single.corrected == 0
    assert code.encode(np.zeros((0, 7), dtype=int)).shape == (0, 15)
    wide = fb.ShortenedCode(fb.ReedSolomonCode(1023, 993, b=0), 479)
    assert wide.encode(np.full(514, 1023)).dtype == np.uint16
    for bad in (np.ones(6, dtype=int), np.ones((2, 2, 7), dtype=int), np.full(7, 2), np.full(7, -1)):
        with pytest.raises(ValueError):
            code.encode(bad)
    with pytest.raises(TypeError):
        code.encode(np.ones(7))


def test_codes_from_polynomials_and_matrices():
    cyclic = fb.CyclicCode(7, 0b1011)
    assert cyclic.generator_poly == fb.GFPoly.from_int(0b1011)
    assert np.array_equal(np.array(cyclic.G), np.array(fb.HammingCode(3).G))
    raw = fb.CyclicCode.generator_matrix_from_poly(7, 0b1011, systematic=False)
    assert np.array_equal(raw.to_numpy()[-1], [0, 0, 0, 1, 0, 1, 1])
    assert (raw @ cyclic.H.T).is_zero()

    from_g = fb.LinearBlockCode(raw)
    message = np.array([1, 0, 1, 1])
    word = from_g.encode(message)
    word[2] ^= 1
    assert np.array_equal(from_g.decode(word).message, message)
    from_h = fb.LinearBlockCode.from_parity_check(np.array(cyclic.H))
    assert from_h.G == cyclic.G
    assert fb.BCHCode.from_generator_poly(15, 0b111010001).t == 2


def test_wrappers_keep_their_base_alive():
    code = fb.ExtendedCode(fb.ShortenedCode(fb.BCHCode(63, 2), 10))
    assert (code.n, code.k) == (54, 41)
    message = np.random.default_rng(0).integers(0, 2, code.k)
    word = code.encode(message)
    word[[3, 40]] ^= 1
    assert np.array_equal(code.decode(word).message, message)


def test_link_chain_by_hand():
    rng = np.random.default_rng(4)
    code, qam = fb.ReedSolomonCode(15, 11), fb.QAM16()
    message = rng.integers(0, 16, (200, 11))
    bits = fb.symbols_to_bits(code.encode(message), 4)
    assert bits.shape == (200, 60)
    channel = fb.AwgnChannel(16.0, seed=1)
    received = channel.transmit(qam.modulate(bits.ravel()))
    llr = qam.demodulate_llr(received, channel.n0, fb.LlrMethod.MAX_LOG).reshape(200, 60)
    hard = qam.demodulate_hard(received).reshape(200, 60)
    assert np.array_equal(llr < 0, hard)
    assert 0 < np.sum(hard != bits) < 200
    from_llr = code.decode_llr(llr)
    from_hard = code.decode(fb.bits_to_symbols(hard, 4))
    assert np.array_equal(from_llr.message, from_hard.message)
    assert np.mean(np.all(from_llr.message == message, axis=1)) > 0.95
