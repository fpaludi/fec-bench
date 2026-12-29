"""Compare with the independent `galois` package."""

import os

# galois decodes with one numba thread per core. On a busy machine those threads
# compete with each other and a run of seconds takes many minutes.
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import galois
import numpy as np
import pytest

import fec_bench as fb

rng = np.random.default_rng(1)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 8, 10])
def test_field_arithmetic(degree: int) -> None:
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
    assert np.array_equal(ours.add(left, right), theirs(left) + theirs(right))
    assert np.array_equal(ours.mul(left, right), theirs(left) * theirs(right))
    assert np.array_equal(ours.div(left, right), theirs(left) / theirs(right))
    assert np.array_equal(ours.pow(right, exponent), theirs(right) ** exponent)
    if degree > 1:
        assert np.array_equal(ours.log(right), theirs(right).log())


def test_matrix_and_polynomial_arithmetic() -> None:
    ours, theirs = fb.GaloisField(4), galois.GF(16)
    left, right = rng.integers(0, 16, (5, 6)), rng.integers(0, 16, (6, 4))
    product = fb.GFMatrix(ours, left) @ fb.GFMatrix(ours, right)
    assert np.array_equal(np.array(product), theirs(left) @ theirs(right))
    assert np.array_equal(np.array(fb.GFMatrix(ours, left).rref()), theirs(left).row_reduce())
    dividend, divisor = rng.integers(1, 16, 9), rng.integers(1, 16, 4)
    quotient, remainder = divmod(fb.GFPoly(ours, dividend), fb.GFPoly(ours, divisor))
    expected = divmod(galois.Poly(dividend, field=theirs), galois.Poly(divisor, field=theirs))
    assert np.array_equal(quotient.coeffs, expected[0].coeffs)
    assert np.array_equal(remainder.coeffs, expected[1].coeffs)


def corrupt(words: np.ndarray, count: int, order: int) -> np.ndarray:
    out = np.array(words, dtype=np.int64)
    for row in out:
        where = rng.choice(len(row), count, replace=False)
        row[where] ^= rng.integers(1, order, count)
    return out


@pytest.mark.parametrize(("length", "capability"), [(15, 2), (63, 4), (255, 2), (255, 10)])
def test_bch(length: int, capability: int) -> None:
    ours = fb.BCHCode(length, capability)
    field = galois.GF(length + 1, irreducible_poly=ours.locator_field.primitive_poly)
    alpha = int(ours.locator_field.alpha)
    theirs = galois.BCH(length, d=2 * capability + 1, extension_field=field, alpha=alpha)
    assert (ours.codeword_length, ours.message_length) == (theirs.n, theirs.k)
    assert np.array_equal(ours.generator_poly.coeffs, theirs.generator_poly.coeffs)
    assert np.array_equal(np.array(ours.generator_matrix), theirs.G)
    messages = rng.integers(0, 2, (50, ours.message_length))
    words = ours.encode(messages)
    assert np.array_equal(words, theirs.encode(messages))
    for count in (0, 1, capability):
        received = corrupt(words, count, 2)
        assert np.array_equal(ours.decode(received).message, messages)
        assert np.array_equal(theirs.decode(galois.GF2(received)), messages)


@pytest.mark.parametrize(
    ("length", "dimension", "first_root"), [(15, 9, 1), (255, 239, 0), (255, 223, 1)]
)
def test_reed_solomon(length: int, dimension: int, first_root: int) -> None:
    ours = fb.ReedSolomonCode(length, dimension, first_root=first_root)
    field = galois.GF(length + 1, irreducible_poly=ours.field.primitive_poly)
    theirs = galois.ReedSolomon(
        length, dimension, field=field, alpha=int(ours.field.alpha), c=first_root
    )
    assert np.array_equal(ours.generator_poly.coeffs, theirs.generator_poly.coeffs)
    messages = rng.integers(0, length + 1, (50, dimension))
    words = ours.encode(messages)
    assert np.array_equal(words, theirs.encode(messages))
    # Past t errors both must agree on failure or on the same wrong codeword.
    for count in (0, 1, ours.correctable_errors, ours.correctable_errors + 1):
        received = corrupt(words, count, length + 1)
        result = ours.decode(received)
        decoded, errors = theirs.decode(field(received), return_errors=True)
        assert np.array_equal(result.success, errors >= 0)
        assert np.array_equal(result.message[result.success], decoded[errors >= 0])
        assert np.array_equal(result.corrected[result.success], errors[errors >= 0])
