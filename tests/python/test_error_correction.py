"""End to end: encode, add an exact number of symbol errors, decode, compare.

Every code runs with each number of errors from 1 to its correction capability
t, and five error patterns for each number. That is 5 * t tests per code.
"""

from collections.abc import Callable

import numpy as np
import pytest

import fec_bench as fb

Pattern = Callable[[int, int, np.random.Generator], np.ndarray]

G_5_2 = [[1, 1, 1, 0, 1], [0, 1, 0, 1, 1]]  # distance 3, not systematic
H_6_3 = [[1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1]]  # distance 3
GOLAY = 0b101011100011  # x^11 + x^9 + x^7 + x^6 + x^5 + x + 1

# (code, number of symbol errors it must correct). The number is written here, not
# read from the code, so that a wrong code.correctable_errors cannot hide a failure.
CODES = [
    (fb.LinearBlockCode(G_5_2), 1),
    (fb.LinearBlockCode.from_parity_check(H_6_3), 1),
    (fb.CyclicCode(23, GOLAY), 3),
    (fb.HammingCode(3), 1),
    (fb.HammingCode(4), 1),
    (fb.HammingCode(7), 1),
    (fb.BCHCode(15, correctable_errors=3), 3),
    (fb.BCHCode(63, correctable_errors=5), 5),
    (fb.BCHCode(255, correctable_errors=2), 2),
    (fb.BCHCode(1023, correctable_errors=8), 8),
    (fb.ReedSolomonCode(7, 3), 2),
    (fb.ReedSolomonCode(15, 9), 3),
    (fb.ReedSolomonCode(255, 239, field=fb.GaloisField(8, 0x11D), first_root=0), 8),
    (fb.ReedSolomonCode(255, 223), 16),
    (fb.ShortenedCode(fb.BCHCode(63, correctable_errors=3), 20), 3),
    (fb.ShortenedCode(fb.ReedSolomonCode(1023, 993, first_root=0), 479), 15),
    (fb.ExtendedCode(fb.HammingCode(3)), 1),
    (fb.ExtendedCode(fb.BCHCode(255, correctable_errors=2)), 2),
]

PATTERNS: dict[str, Pattern] = {
    "first-symbols": lambda _length, errors, _rng: np.arange(errors),
    "last-symbols": lambda length, errors, _rng: np.arange(length - errors, length),
    "evenly-spread": lambda length, errors, _rng: (
        (2 * np.arange(errors) + 1) * length // (2 * errors)
    ),
    "random-1": lambda length, errors, rng: rng.choice(length, errors, replace=False),
    "random-2": lambda length, errors, rng: rng.choice(length, errors, replace=False),
}

CASES = [
    pytest.param(code, errors, pattern, id=f"{code.name}-{errors}err-{pattern}")
    for code, capability in CODES
    for errors in range(1, capability + 1)
    for pattern in PATTERNS
]


def make_rng(code: fb.BlockCode, errors: int, pattern: str) -> np.random.Generator:
    """Reproducible, and different for every case."""
    return np.random.default_rng([
        code.codeword_length,
        code.message_length,
        errors,
        list(PATTERNS).index(pattern),
    ])


def add_errors(
    code: fb.BlockCode, codeword: np.ndarray, positions: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Change the symbols at `positions` to a different value of the alphabet."""
    received = codeword.copy()
    received[positions] ^= rng.integers(1, code.field.order, len(positions)).astype(codeword.dtype)
    return received


@pytest.mark.parametrize(("code", "errors", "pattern"), CASES)
def test_recovers_the_codeword(code: fb.BlockCode, errors: int, pattern: str) -> None:
    # Arrange
    rng = make_rng(code, errors, pattern)
    message = rng.integers(0, code.field.order, code.message_length)
    codeword = code.encode(message)
    received = add_errors(code, codeword, PATTERNS[pattern](code.codeword_length, errors, rng), rng)
    assert np.count_nonzero(received != codeword) == errors

    # Act
    result = code.decode(received)

    # Assert
    assert result.success
    assert result.corrected == errors
    np.testing.assert_array_equal(result.codeword, codeword)
    assert result.syndrome.shape == (code.codeword_length - code.message_length,)
    assert not result.syndrome.any()
    np.testing.assert_array_equal(result.message, message)


@pytest.mark.parametrize(
    ("code", "capability"), CODES, ids=lambda value: getattr(value, "name", None)
)
def test_reports_its_capability(code: fb.BlockCode, capability: int) -> None:
    # Act and assert
    assert code.correctable_errors == capability


@pytest.mark.parametrize("code", [code for code, _ in CODES], ids=lambda code: code.name)
def test_decodes_without_errors(code: fb.BlockCode) -> None:
    # Arrange
    message = np.random.default_rng(0).integers(0, code.field.order, code.message_length)
    codeword = code.encode(message)

    # Act
    result = code.decode(codeword)

    # Assert
    assert result.success
    assert result.corrected == 0
    np.testing.assert_array_equal(result.message, message)


@pytest.mark.parametrize(
    ("code", "capability"), CODES, ids=lambda value: getattr(value, "name", None)
)
def test_encodes_a_batch(code: fb.BlockCode, capability: int) -> None:
    # Arrange
    messages = np.random.default_rng(1).integers(
        0, code.field.order, (capability + 1, code.message_length)
    )

    # Act
    codewords = code.encode(messages)

    # Assert
    np.testing.assert_array_equal(codewords, [code.encode(message) for message in messages])


@pytest.mark.parametrize(
    ("code", "capability"), CODES, ids=lambda value: getattr(value, "name", None)
)
def test_decodes_a_batch(code: fb.BlockCode, capability: int) -> None:
    """Frame i has i errors, so a frame or a symbol in the wrong place is noticed."""
    # Arrange
    rng = np.random.default_rng(1)
    messages = rng.integers(0, code.field.order, (capability + 1, code.message_length))
    codewords = np.array([code.encode(message) for message in messages])
    received = np.array([
        add_errors(code, word, rng.choice(code.codeword_length, errors, replace=False), rng)
        for errors, word in enumerate(codewords)
    ])

    # Act
    result = code.decode(received)

    # Assert
    assert result.success.tolist() == [True] * (capability + 1)
    assert result.corrected.tolist() == list(range(capability + 1))
    np.testing.assert_array_equal(result.codeword, codewords)
    np.testing.assert_array_equal(result.message, messages)
