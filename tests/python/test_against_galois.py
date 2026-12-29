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


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8, 10])
def test_field_arithmetic(m):
    ours = fb.GaloisField(m)
    theirs = galois.GF2 if m == 1 else galois.GF(
        2**m, irreducible_poly=ours.primitive_poly, primitive_element=int(ours.alpha))
    a = rng.integers(0, 2**m, 500)
    b = rng.integers(1, 2**m, 500)
    e = rng.integers(-20, 20, 500)
    assert np.array_equal(ours.add(a, b), theirs(a) + theirs(b))
    assert np.array_equal(ours.mul(a, b), theirs(a) * theirs(b))
    assert np.array_equal(ours.div(a, b), theirs(a) / theirs(b))
    assert np.array_equal(ours.pow(b, e), theirs(b) ** e)
    if m > 1:
        assert np.array_equal(ours.log(b), theirs(b).log())


def test_matrix_and_polynomial_arithmetic():
    ours, theirs = fb.GaloisField(4), galois.GF(16)
    a, b = rng.integers(0, 16, (5, 6)), rng.integers(0, 16, (6, 4))
    assert np.array_equal(np.array(fb.GFMatrix(ours, a) @ fb.GFMatrix(ours, b)), theirs(a) @ theirs(b))
    assert np.array_equal(np.array(fb.GFMatrix(ours, a).rref()), theirs(a).row_reduce())
    p, q = rng.integers(1, 16, 9), rng.integers(1, 16, 4)
    quotient, remainder = divmod(fb.GFPoly(ours, p), fb.GFPoly(ours, q))
    expected = divmod(galois.Poly(p, field=theirs), galois.Poly(q, field=theirs))
    assert np.array_equal(quotient.coeffs, expected[0].coeffs)
    assert np.array_equal(remainder.coeffs, expected[1].coeffs)


def corrupt(words, count, order):
    out = np.array(words, dtype=np.int64)
    for row in out:
        where = rng.choice(len(row), count, replace=False)
        row[where] ^= rng.integers(1, order, count)
    return out


@pytest.mark.parametrize(("n", "t"), [(15, 2), (63, 4), (255, 2), (255, 10)])
def test_bch(n, t):
    ours = fb.BCHCode(n, t)
    field = galois.GF(n + 1, irreducible_poly=ours.locator_field.primitive_poly)
    theirs = galois.BCH(n, d=2 * t + 1, extension_field=field, alpha=int(ours.locator_field.alpha))
    assert (ours.n, ours.k) == (theirs.n, theirs.k)
    assert np.array_equal(ours.generator_poly.coeffs, theirs.generator_poly.coeffs)
    assert np.array_equal(np.array(ours.G), theirs.G)
    messages = rng.integers(0, 2, (50, ours.k))
    words = ours.encode(messages)
    assert np.array_equal(words, theirs.encode(messages))
    for count in (0, 1, t):
        received = corrupt(words, count, 2)
        assert np.array_equal(ours.decode(received).message, messages)
        assert np.array_equal(theirs.decode(galois.GF2(received)), messages)


@pytest.mark.parametrize(("n", "k", "b"), [(15, 9, 1), (255, 239, 0), (255, 223, 1)])
def test_reed_solomon(n, k, b):
    ours = fb.ReedSolomonCode(n, k, b=b)
    field = galois.GF(n + 1, irreducible_poly=ours.field.primitive_poly)
    theirs = galois.ReedSolomon(n, k, field=field, alpha=int(ours.field.alpha), c=b)
    assert np.array_equal(ours.generator_poly.coeffs, theirs.generator_poly.coeffs)
    messages = rng.integers(0, n + 1, (50, k))
    words = ours.encode(messages)
    assert np.array_equal(words, theirs.encode(messages))
    # Past t errors both must agree on failure or on the same wrong codeword.
    for count in (0, 1, ours.t, ours.t + 1):
        received = corrupt(words, count, n + 1)
        result = ours.decode(received)
        decoded, errors = theirs.decode(field(received), return_errors=True)
        assert np.array_equal(result.success, errors >= 0)
        assert np.array_equal(result.message[result.success], decoded[errors >= 0])
        assert np.array_equal(result.corrected[result.success], errors[errors >= 0])
