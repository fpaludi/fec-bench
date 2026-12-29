"""End to end: encode, add an exact number of symbol errors, decode, compare.

Every code runs with each number of errors from 1 to its correction capability
t, and five error patterns for each number. That is 5 * t tests per code.
"""

import numpy as np
import pytest

import fec_bench as fb

G_5_2 = [[1, 1, 1, 0, 1], [0, 1, 0, 1, 1]]  # distance 3, not systematic
H_6_3 = [[1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1]]  # distance 3
GOLAY = 0b101011100011  # x^11 + x^9 + x^7 + x^6 + x^5 + x + 1

# (code, number of symbol errors it must correct). The capability is written
# here, not read from code.t, so that a wrong code.t cannot hide a failure.
CODES = [
    (fb.LinearBlockCode(G_5_2), 1),
    (fb.LinearBlockCode.from_parity_check(H_6_3), 1),
    (fb.CyclicCode(23, GOLAY), 3),
    (fb.HammingCode(3), 1),
    (fb.HammingCode(4), 1),
    (fb.HammingCode(7), 1),
    (fb.BCHCode(15, t=3), 3),
    (fb.BCHCode(63, t=5), 5),
    (fb.BCHCode(255, t=2), 2),
    (fb.BCHCode(1023, t=8), 8),
    (fb.ReedSolomonCode(7, 3), 2),
    (fb.ReedSolomonCode(15, 9), 3),
    (fb.ReedSolomonCode(255, 239, field=fb.GaloisField(8, 0x11D), b=0), 8),
    (fb.ReedSolomonCode(255, 223), 16),
    (fb.ShortenedCode(fb.BCHCode(63, t=3), 20), 3),
    (fb.ShortenedCode(fb.ReedSolomonCode(1023, 993, b=0), 479), 15),
    (fb.ExtendedCode(fb.HammingCode(3)), 1),
    (fb.ExtendedCode(fb.BCHCode(255, t=2)), 2),
]

PATTERNS = {
    "first-symbols": lambda n, errors, rng: np.arange(errors),
    "last-symbols": lambda n, errors, rng: np.arange(n - errors, n),
    "evenly-spread": lambda n, errors, rng: (2 * np.arange(errors) + 1) * n // (2 * errors),
    "random-1": lambda n, errors, rng: rng.choice(n, errors, replace=False),
    "random-2": lambda n, errors, rng: rng.choice(n, errors, replace=False),
}

CASES = [
    pytest.param(code, errors, pattern, id=f"{code.name}-{errors}err-{pattern}")
    for code, capability in CODES
    for errors in range(1, capability + 1)
    for pattern in PATTERNS
]


def make_rng(code, errors, pattern):
    """Reproducible, and different for every case."""
    return np.random.default_rng([code.n, code.k, errors, list(PATTERNS).index(pattern)])


def add_errors(code, codeword, positions, rng):
    """Change the symbols at `positions` to a different value of the alphabet."""
    received = codeword.copy()
    received[positions] ^= rng.integers(1, code.field.order, len(positions)).astype(codeword.dtype)
    return received


@pytest.mark.parametrize(("code", "errors", "pattern"), CASES)
def test_recovers_the_codeword(code, errors, pattern):
    rng = make_rng(code, errors, pattern)
    message = rng.integers(0, code.field.order, code.k)
    codeword = code.encode(message)
    received = add_errors(code, codeword, PATTERNS[pattern](code.n, errors, rng), rng)
    assert np.count_nonzero(received != codeword) == errors

    result = code.decode(received)

    assert result.success
    assert result.corrected == errors
    np.testing.assert_array_equal(result.codeword, codeword)
    np.testing.assert_array_equal(result.message, message)


@pytest.mark.parametrize(("code", "capability"), CODES, ids=lambda value: getattr(value, "name", None))
def test_capability_and_error_free_decoding(code, capability):
    assert code.t == capability
    message = np.random.default_rng(0).integers(0, code.field.order, code.k)
    result = code.decode(code.encode(message))
    assert result.success and result.corrected == 0
    np.testing.assert_array_equal(result.message, message)
