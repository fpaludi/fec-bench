"""Compare with the independent `galois` package."""

import functools
import os

# galois decodes with one numba thread per core. On a busy machine those threads
# compete with each other and a run of seconds takes many minutes.
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import galois
import numpy as np
import pytest

import fec_bench as fb

rng = np.random.default_rng(1)

BCH_CODES = pytest.mark.parametrize(
    ("length", "capability"), [(15, 2), (63, 4), (255, 2), (255, 10)]
)
REED_SOLOMON_CODES = pytest.mark.parametrize(
    ("length", "dimension", "first_root"), [(15, 9, 1), (255, 239, 0), (255, 223, 1)]
)


def corrupt(words: np.ndarray, count: int, order: int) -> np.ndarray:
    out = np.array(words, dtype=np.int64)
    for row in out:
        where = rng.choice(len(row), count, replace=False)
        row[where] ^= rng.integers(1, order, count)
    return out


@functools.cache
def bch_pair(length: int, capability: int) -> tuple[fb.BCHCode, galois.BCH]:
    """The same code in both packages."""
    ours = fb.BCHCode(length, capability)
    field = galois.GF(length + 1, irreducible_poly=ours.locator_field.primitive_poly)
    alpha = int(ours.locator_field.alpha)
    return ours, galois.BCH(length, d=2 * capability + 1, extension_field=field, alpha=alpha)


@functools.cache
def reed_solomon_pair(
    length: int, dimension: int, first_root: int
) -> tuple[fb.ReedSolomonCode, galois.ReedSolomon]:
    """The same code in both packages."""
    ours = fb.ReedSolomonCode(length, dimension, first_root=first_root)
    field = galois.GF(length + 1, irreducible_poly=ours.field.primitive_poly)
    return ours, galois.ReedSolomon(
        length, dimension, field=field, alpha=int(ours.field.alpha), c=first_root
    )


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 8, 10])
def test_field_arithmetic(degree: int) -> None:
    # Arrange
    ours = fb.GaloisField(degree)
    theirs = (
        galois.GF2
        if degree == 1
        else galois.GF(
            2**degree, irreducible_poly=ours.primitive_poly, primitive_element=int(ours.alpha)
        )
    )
    left = rng.integers(0, 2**degree, 500)
    right = rng.integers(1, 2**degree, 500)
    exponent = rng.integers(-20, 20, 500)

    # Act and assert
    assert np.array_equal(ours.add(left, right), theirs(left) + theirs(right))
    assert np.array_equal(ours.mul(left, right), theirs(left) * theirs(right))
    assert np.array_equal(ours.div(left, right), theirs(left) / theirs(right))
    assert np.array_equal(ours.pow(right, exponent), theirs(right) ** exponent)
    if degree > 1:
        assert np.array_equal(ours.log(right), theirs(right).log())


def test_matrix_product() -> None:
    # Arrange
    ours, theirs = fb.GaloisField(4), galois.GF(16)
    left, right = rng.integers(0, 16, (5, 6)), rng.integers(0, 16, (6, 4))

    # Act
    product = fb.GFMatrix(ours, left) @ fb.GFMatrix(ours, right)

    # Assert
    assert np.array_equal(np.array(product), theirs(left) @ theirs(right))


def test_row_reduction() -> None:
    # Arrange
    ours, theirs = fb.GaloisField(4), galois.GF(16)
    matrix = rng.integers(0, 16, (5, 6))

    # Act
    reduced = fb.GFMatrix(ours, matrix).rref()

    # Assert
    assert np.array_equal(np.array(reduced), theirs(matrix).row_reduce())


def test_polynomial_division() -> None:
    # Arrange
    ours, theirs = fb.GaloisField(4), galois.GF(16)
    dividend, divisor = rng.integers(1, 16, 9), rng.integers(1, 16, 4)
    expected = divmod(galois.Poly(dividend, field=theirs), galois.Poly(divisor, field=theirs))

    # Act
    quotient, remainder = divmod(fb.GFPoly(ours, dividend), fb.GFPoly(ours, divisor))

    # Assert
    assert np.array_equal(quotient.coeffs, expected[0].coeffs)
    assert np.array_equal(remainder.coeffs, expected[1].coeffs)


@BCH_CODES
def test_bch_definition(length: int, capability: int) -> None:
    # Act
    ours, theirs = bch_pair(length, capability)

    # Assert
    assert (ours.codeword_length, ours.message_length) == (theirs.n, theirs.k)
    assert np.array_equal(ours.generator_poly.coeffs, theirs.generator_poly.coeffs)
    assert np.array_equal(np.array(ours.generator_matrix), theirs.G)


@BCH_CODES
def test_bch_encoding(length: int, capability: int) -> None:
    # Arrange
    ours, theirs = bch_pair(length, capability)
    messages = rng.integers(0, 2, (50, ours.message_length))

    # Act
    words = ours.encode(messages)

    # Assert
    assert np.array_equal(words, theirs.encode(messages))


@BCH_CODES
def test_bch_decoding(length: int, capability: int) -> None:
    ours, theirs = bch_pair(length, capability)
    for count in (0, 1, capability):
        # Arrange
        messages = rng.integers(0, 2, (50, ours.message_length))
        received = corrupt(theirs.encode(messages), count, 2)

        # Act
        decoded = ours.decode(received).message

        # Assert
        assert np.array_equal(decoded, messages)
        assert np.array_equal(theirs.decode(galois.GF2(received)), messages)


@REED_SOLOMON_CODES
def test_reed_solomon_definition(length: int, dimension: int, first_root: int) -> None:
    # Act
    ours, theirs = reed_solomon_pair(length, dimension, first_root)

    # Assert
    assert np.array_equal(ours.generator_poly.coeffs, theirs.generator_poly.coeffs)


@REED_SOLOMON_CODES
def test_reed_solomon_encoding(length: int, dimension: int, first_root: int) -> None:
    # Arrange
    ours, theirs = reed_solomon_pair(length, dimension, first_root)
    messages = rng.integers(0, length + 1, (50, dimension))

    # Act
    words = ours.encode(messages)

    # Assert
    assert np.array_equal(words, theirs.encode(messages))


@REED_SOLOMON_CODES
def test_reed_solomon_decoding(length: int, dimension: int, first_root: int) -> None:
    """Past t errors both must agree on failure or on the same wrong codeword."""
    ours, theirs = reed_solomon_pair(length, dimension, first_root)
    for count in (0, 1, ours.correctable_errors, ours.correctable_errors + 1):
        # Arrange
        messages = rng.integers(0, length + 1, (50, dimension))
        received = corrupt(theirs.encode(messages), count, length + 1)
        decoded, errors = theirs.decode(theirs.field(received), return_errors=True)

        # Act
        result = ours.decode(received)

        # Assert
        assert np.array_equal(result.success, errors >= 0)
        assert np.array_equal(result.message[result.success], decoded[errors >= 0])
        assert np.array_equal(result.corrected[result.success], errors[errors >= 0])
