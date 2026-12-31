from typing import NamedTuple

import numpy as np
import pytest

import fec_bench as fb

# Three messages of BCHCode(15, 2) and their codewords, which are multiples of
# g(x) = x^8 + x^7 + x^6 + x^4 + 1: g, (x + 1) g, and their sum x g.
MESSAGES = np.array([[0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1, 1]])
PARITY = [[1, 1, 0, 1, 0, 0, 0, 1], [0, 1, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 0, 0, 1, 0]]
WORDS = np.hstack([MESSAGES, PARITY]).astype(np.uint8)


def test_field_element_arithmetic() -> None:
    # Arrange
    field = fb.GaloisField(8, 0x11D)
    alpha = field.alpha

    # Act and assert
    assert (alpha**8).value == 0x1D
    assert alpha**-1 * alpha == field(1)
    assert (field(7) / field(9)) * field(9) == field(7)
    assert field(5) + field(5) == field(0)
    assert field(29).log() == 8


def test_minimal_polynomial_as_text() -> None:
    # Arrange
    element = fb.GaloisField(8, 0x11D).alpha ** 3

    # Act
    text = str(element.minimal_polynomial())

    # Assert
    assert text == "x^8 + x^6 + x^5 + x^4 + x^2 + x + 1"


def test_fields_are_equal_when_their_polynomials_are() -> None:
    # Arrange
    field = fb.GaloisField(8, 0x11D)

    # Act and assert
    assert field == fb.GaloisField(8)
    assert field != fb.GaloisField(8, 0x12B)


def test_powers_with_unsigned_64_bit_exponents() -> None:
    # Arrange
    field = fb.GaloisField(8, 0x11D)
    # alpha = 2 has order 255 and 2^8 = 1 modulo 255, so 2^63 = 2^7 = 128 and 2^64 - 1 = 0.
    # The published table of this field has alpha^128 = 133.
    base = [2, 2, 0, 0, 2]
    exponent = np.array([2**63, 2**64 - 1, 2**64 - 1, 0, 8], dtype=np.uint64)

    # Act
    powers = field.pow(base, exponent)

    # Assert
    np.testing.assert_array_equal(powers, [133, 1, 0, 1, 0x1D])
    assert field.pow(2, 2**63) == 133


def test_field_rejects_bad_operands() -> None:
    # Arrange
    field = fb.GaloisField(8, 0x11D)

    # Act and assert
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


def test_encodes_one_message() -> None:
    # Arrange
    code = fb.BCHCode(15, 2)

    # Act
    word = code.encode(MESSAGES[1])

    # Assert
    assert word.dtype == np.uint8
    np.testing.assert_array_equal(word, WORDS[1])


def test_encodes_a_batch_of_booleans() -> None:
    # Arrange
    code = fb.BCHCode(15, 2)

    # Act
    words = code.encode(MESSAGES.astype(bool))

    # Assert
    assert words.dtype == np.uint8
    np.testing.assert_array_equal(words, WORDS)


def test_encodes_an_empty_batch() -> None:
    # Arrange
    code = fb.BCHCode(15, 2)

    # Act
    words = code.encode(np.zeros((0, 7), dtype=int))

    # Assert
    assert words.shape == (0, 15)


def test_symbols_over_8_bits_are_uint16() -> None:
    # Arrange
    code = fb.ShortenedCode(fb.ReedSolomonCode(1023, 993, first_root=0), 479)

    # Act
    word = code.encode(np.full(514, 1023))

    # Assert
    assert word.dtype == np.uint16


def test_decodes_one_word() -> None:
    # Arrange
    code = fb.BCHCode(15, 2)

    # Act
    result = code.decode(WORDS[1])

    # Assert
    assert result.success is True
    assert result.corrected == 0
    np.testing.assert_array_equal(result.message, MESSAGES[1])
    np.testing.assert_array_equal(result.codeword, WORDS[1])


def test_decodes_a_batch() -> None:
    # Arrange
    code = fb.BCHCode(15, 2)

    # Act
    result = code.decode(WORDS)

    # Assert
    np.testing.assert_array_equal(result.message, MESSAGES)
    np.testing.assert_array_equal(result.codeword, WORDS)
    assert result.corrected.tolist() == [0, 0, 0]
    assert result.success.tolist() == [True, True, True]


def test_encode_rejects_bad_messages() -> None:
    # Arrange
    code = fb.BCHCode(15, 2)

    # Act and assert
    for bad in (np.ones(6, dtype=int), np.ones((2, 2, 7), dtype=int)):
        with pytest.raises(ValueError, match="expected shape"):
            code.encode(bad)
    for bad in (np.full(7, 2), np.full(7, -1)):
        with pytest.raises(ValueError, match="symbol"):
            code.encode(bad)
    with pytest.raises(TypeError, match="expected an array of integers"):
        code.encode(np.ones(7))


def test_syndrome_tells_which_frames_failed() -> None:
    # Arrange
    code = fb.ExtendedCode(fb.HammingCode(3))
    word = code.encode([1, 0, 1, 1])
    received = np.array([word, word, word])
    received[1, 0] ^= 1  # corrected
    received[2, :2] ^= 1  # one error too many: detected, not corrected

    # Act
    result = code.decode(received)

    # Assert
    assert result.success.tolist() == [True, True, False]
    assert result.corrected.tolist() == [0, 1, 0]
    # The failed frame comes back as it was received.
    np.testing.assert_array_equal(result.codeword, [word, word, received[2]])
    np.testing.assert_array_equal(result.message, [word[:4], word[:4], received[2, :4]])
    assert result.syndrome.shape == (3, 4)
    assert not result.syndrome[:2].any()
    assert np.array_equal(result.syndrome[2], code.syndrome(received[2]))
    assert result.syndrome[2].any()


def test_syndrome_and_is_codeword_take_only_one_word() -> None:
    # Arrange
    code = fb.BCHCode(15, 2)
    word = WORDS[1]

    # Act and assert
    assert code.is_codeword(word)
    for bad in (word.reshape(3, 5), word.reshape(1, 15), word[:14]):
        with pytest.raises(ValueError, match=r"expected shape \(15,\)"):
            code.syndrome(bad)
        with pytest.raises(ValueError, match=r"expected shape \(15,\)"):
            code.is_codeword(bad)


def test_syndrome_of_a_wrong_codeword_is_zero() -> None:
    """Three errors lead to another codeword."""
    # Arrange
    code = fb.ExtendedCode(fb.HammingCode(3))
    received = code.encode([1, 0, 1, 1])
    received[:3] ^= 1

    # Act
    result = code.decode(received)

    # Assert
    assert not np.array_equal(result.message, [1, 0, 1, 1])
    assert result.success
    assert result.syndrome.shape == (4,)
    assert not result.syndrome.any()


def test_cyclic_code_from_an_integer() -> None:
    # Act
    code = fb.CyclicCode(7, 0b1011)

    # Assert
    assert code.generator_poly == fb.GFPoly.from_int(0b1011)
    assert np.array_equal(
        np.array(code.generator_matrix), np.array(fb.HammingCode(3).generator_matrix)
    )


def test_generator_polynomial_from_a_numpy_integer() -> None:
    # Act
    code = fb.CyclicCode(7, np.int64(0b1011))

    # Assert
    assert code.generator_poly == fb.GFPoly.from_int(0b1011)


def test_generator_polynomial_of_a_wrong_type() -> None:
    # Act and assert
    for bad in ([1, 0, 1, 1], 11.0, "1011", None):
        with pytest.raises(TypeError, match="expected a GFPoly or an integer bit mask"):
            fb.CyclicCode(7, bad)


def test_bch_code_rejects_a_capability_that_overflows() -> None:
    # Act and assert
    for bad in (8, 2**30, 2**31 - 1):
        with pytest.raises(ValueError, match="1 <= correctable_errors < codeword_length / 2"):
            fb.BCHCode(15, bad)


def test_generator_matrix_that_is_not_systematic() -> None:
    # Arrange
    parity_check = fb.CyclicCode(7, 0b1011).parity_check_matrix

    # Act
    generator = fb.CyclicCode.generator_matrix_from_poly(7, 0b1011, systematic=False)

    # Assert
    assert np.array_equal(generator.to_numpy()[-1], [0, 0, 0, 1, 0, 1, 1])
    assert (generator @ parity_check.transpose()).is_zero()


def test_linear_code_from_a_generator_matrix() -> None:
    # Arrange
    code = fb.LinearBlockCode(fb.CyclicCode.generator_matrix_from_poly(7, 0b1011, systematic=False))
    message = np.array([1, 0, 1, 1])
    received = code.encode(message)
    received[2] ^= 1

    # Act
    result = code.decode(received)

    # Assert
    assert np.array_equal(result.message, message)


def test_linear_code_from_a_parity_check_matrix() -> None:
    # Arrange
    cyclic = fb.CyclicCode(7, 0b1011)

    # Act
    code = fb.LinearBlockCode.from_parity_check(np.array(cyclic.parity_check_matrix))

    # Assert
    assert code.generator_matrix == cyclic.generator_matrix


def test_bch_code_from_a_generator_polynomial() -> None:
    # Act
    code = fb.BCHCode.from_generator_poly(15, 0b111010001)

    # Assert
    assert code.correctable_errors == 2


def test_wrappers_keep_their_base_alive() -> None:
    # Arrange
    code = fb.ExtendedCode(fb.ShortenedCode(fb.BCHCode(63, 2), 10))
    message = np.random.default_rng(0).integers(0, 2, 41)
    received = code.encode(message)
    received[[3, 40]] ^= 1

    # Act
    result = code.decode(received)

    # Assert
    assert (code.codeword_length, code.message_length) == (54, 41)
    assert np.array_equal(result.message, message)


class Link(NamedTuple):
    """200 frames of RS(15,11) over 16QAM, before and after the channel."""

    code: fb.ReedSolomonCode
    message: np.ndarray
    bits: np.ndarray
    llr: np.ndarray
    hard: np.ndarray


@pytest.fixture(scope="module")
def link() -> Link:
    code, qam = fb.ReedSolomonCode(15, 11), fb.QAM16()
    message = np.random.default_rng(4).integers(0, 16, (200, 11))
    bits = fb.symbols_to_bits(code.encode(message), 4)
    channel = fb.AwgnChannel(16.0, seed=1)
    received = channel.transmit(qam.modulate(bits.ravel()))
    llr = qam.demodulate_llr(received, channel.noise_variance, fb.LlrMethod.MAX_LOG)
    hard = qam.demodulate_hard(received)
    return Link(code, message, bits, llr.reshape(200, 60), hard.reshape(200, 60))


def test_llr_signs_are_the_hard_decisions(link: Link) -> None:
    # Act
    decisions = link.llr < 0

    # Assert
    assert link.bits.shape == (200, 60)
    assert np.array_equal(decisions, link.hard)
    assert 0 < np.sum(link.hard != link.bits) < 200


def test_llrs_and_hard_decisions_decode_alike(link: Link) -> None:
    # Arrange
    symbols = fb.bits_to_symbols(link.hard, 4)

    # Act
    from_llr = link.code.decode_llr(link.llr)
    from_hard = link.code.decode(symbols)

    # Assert
    for attribute in ("message", "codeword", "corrected", "success", "syndrome"):
        np.testing.assert_array_equal(getattr(from_llr, attribute), getattr(from_hard, attribute))
    assert np.mean(np.all(from_llr.message == link.message, axis=1)) > 0.95
