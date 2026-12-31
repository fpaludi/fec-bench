# Polynomials and matrices

[Back to the README](../README.md) · Previous: [Codes](codes.md) · Next: [BER sweeps](ber-sweeps.md)

Use this page to look inside a code, or to define one from the generator polynomial or the matrix in a paper or a standard.

- [Look inside a code](#look-inside-a-code)
- [A cyclic code from its polynomial](#a-cyclic-code-from-its-polynomial)
- [Systematic or not](#systematic-or-not)
- [Any linear code from a matrix](#any-linear-code-from-a-matrix)
- [Check a code](#check-a-code)
- [Work with polynomials and matrices](#work-with-polynomials-and-matrices)

## Look inside a code

Every code has a generator matrix G and a parity-check matrix H. A codeword is message · G, and a word is a codeword only if H times it is zero. Cyclic, Hamming, BCH and Reed-Solomon codes also have a generator polynomial.

```python
import numpy as np
import fec_bench as fb

bch = fb.BCHCode(255, correctable_errors=2)
G, H = bch.generator_matrix, bch.parity_check_matrix
print("g(x) =", bch.generator_poly)
print("G:", G.shape, " H:", H.shape)
print("G times H transposed is zero:", (G @ H.transpose()).is_zero())
```

```text
g(x) = x^16 + x^14 + x^13 + x^11 + x^10 + x^9 + x^8 + x^6 + x^5 + x + 1
G: (239, 255)  H: (16, 255)
G times H transposed is zero: True
```

They are `GFPoly` and `GFMatrix` objects. `matrix.to_numpy()` or `np.array(matrix)` gives a NumPy array.

## A cyclic code from its polynomial

A cyclic code of length *n* is defined by a polynomial g(x) that divides x^n - 1. Its degree is the number of parity symbols. Give a binary polynomial as a bit mask, as with [fields](finite-fields.md#create-a-field): x^3 + x + 1 is `0b1011`.

```python
code = fb.CyclicCode(7, 0b1011)
print(code.name, "corrects", code.correctable_errors, "error")
print("g(x) =", code.generator_poly)
print("h(x) =", code.check_poly)
print(code.generator_matrix.to_numpy())
```

```text
Cyclic(7,4) corrects 1 error
g(x) = x^3 + x + 1
h(x) = x^4 + x^2 + x + 1
[[1 0 0 0 1 0 1]
 [0 1 0 0 1 1 1]
 [0 0 1 0 1 1 0]
 [0 0 0 1 0 1 1]]
```

This is the Hamming(7,4) code. A polynomial that does not divide x^n - 1 raises a `ValueError`.

If the polynomial belongs to a BCH code, `from_generator_poly` finds its parameters and gives you the algebraic decoder, which also works for long codes:

```python
print(fb.BCHCode.from_generator_poly(15, 0b111010001).name)
```

```text
BCH(15,7,t=2)
```

## Systematic or not

One code has many generator matrices. The systematic one, [I | P], copies the message at the start of the codeword, and is what `encode` uses for cyclic codes. The rows of the other common form are g(x) shifted one place at a time:

```python
shifts = fb.CyclicCode.generator_matrix_from_poly(7, 0b1011, systematic=False)
print(shifts.to_numpy())
print("same code:", (shifts @ code.parity_check_matrix.transpose()).is_zero())
```

```text
[[1 0 1 1 0 0 0]
 [0 1 0 1 1 0 0]
 [0 0 1 0 1 1 0]
 [0 0 0 1 0 1 1]]
same code: True
```

Both generate the same 16 codewords, but assign them to different messages. `CyclicCode.parity_check_matrix_from_poly` does the same for H.

## Any linear code from a matrix

If the code is not cyclic, start from either matrix:

- `fb.LinearBlockCode(G)`: the rows must be independent. G does not need to be systematic, and `encode` uses it as given.
- `fb.LinearBlockCode.from_parity_check(H)`: each row is one parity check. Dependent rows are dropped.

Here each of the three parity bits covers two message bits:

```python
linear = fb.LinearBlockCode.from_parity_check([
    [1, 1, 0, 1, 0, 0],  # bit 3 = bit 0 + bit 1
    [0, 1, 1, 0, 1, 0],  # bit 4 = bit 1 + bit 2
    [1, 0, 1, 0, 0, 1],  # bit 5 = bit 0 + bit 2
])
print(linear.name)
print(linear.generator_matrix.to_numpy())

word = linear.encode([1, 0, 1])
word[0] ^= 1
print("decoded:", linear.decode(word).message)
```

```text
Linear(6,3)
[[1 0 0 1 0 1]
 [0 1 0 1 1 0]
 [0 0 1 0 1 1]]
decoded: [1 0 1]
```

`LinearBlockCode` and `CyclicCode` decode with a table that has an entry for every syndrome, 2^(n-k) for a binary code. It is limited to 20 parity bits, and `decode` raises a `ValueError` above that. `HammingCode`, `BCHCode` and `ReedSolomonCode` do not use the table.

## Check a code

```python
print("minimum distance:", linear.minimum_distance())
print("corrects:", linear.correctable_errors)
print("is a codeword:", linear.is_codeword([1, 0, 1, 1, 1, 0]))
print("syndrome with bit 0 wrong:", linear.syndrome([0, 0, 1, 1, 1, 0]))
```

```text
minimum distance: 3
corrects: 1
is a codeword: True
syndrome with bit 0 wrong: [1 0 1]
```

A code with minimum distance *d* corrects (d - 1) / 2 errors, rounded down. A code with distance 2 therefore corrects none: it only detects. The syndrome with one wrong bit is the column of H at that position, which is how the decoder finds it.

`minimum_distance()` goes through every codeword, so it only accepts messages of up to 20 bits.

## Work with polynomials and matrices

Polynomials have `+`, `-`, `*`, `//`, `%` and `divmod`, and can be called to evaluate them. Coefficients go from the highest degree down.

```python
x7_minus_1 = fb.GFPoly.from_int(0b10000001)
quotient, remainder = divmod(x7_minus_1, fb.GFPoly.from_int(0b1011))
print("quotient:", quotient, " remainder:", remainder)

field = fb.GaloisField(8, 0x11D)
poly = fb.GFPoly.from_roots(field, [1, 2, 4])
print("from its roots:", poly)
print("at the root 2:", poly(field(2)).value)
```

```text
quotient: x^4 + x^2 + x + 1  remainder: 0
from its roots: x^3 + 7x^2 + 14x + 8
at the root 2: 0
```

Matrices have `+`, `@`, `transpose()`, `rank()`, `rref()`, `inv()` and `null_space()`:

```python
matrix = fb.GFMatrix(fb.GaloisField(1), [[1, 1, 0], [0, 1, 1]])
print("rank:", matrix.rank())
print("null space:", matrix.null_space().to_numpy())
```

```text
rank: 2
null space: [[1 1 1]]
```
