# Finite fields

[Back to the README](../README.md) · Next: [Codes](codes.md)

Every code in this library does its arithmetic in a finite field GF(2^m): a set of 2^m elements where you can add, subtract, multiply and divide without leaving the set. You do not need this page to encode and decode, but it helps to build your own codes or to check one against a standard.

- [Create a field](#create-a-field)
- [Elements](#elements)
- [Logarithms and orders](#logarithms-and-orders)
- [Minimal polynomials](#minimal-polynomials)
- [Whole arrays at once](#whole-arrays-at-once)

## Create a field

A field needs its number of bits per element, *m*, and a primitive polynomial of degree *m*. The polynomial is written as a bit mask, where bit *i* is the coefficient of x^i:

```
x^8 + x^4 + x^3 + x^2 + 1  =  1 0001 1101 in binary  =  0x11D
```

```python
import fec_bench as fb

field = fb.GaloisField(8, 0x11D)
print(field)
print(field.order, "elements")
```

```text
GF(2^8, x^8 + x^4 + x^3 + x^2 + 1)
256 elements
```

Without a polynomial, `fb.GaloisField(8)` picks a default. Two fields of the same size with different polynomials are different fields, and mixing their elements raises a `ValueError`. When you follow a standard, always pass its polynomial.

## Elements

Call the field with an integer to get an element. The integer is a compact way to write a polynomial in x with binary coefficients, so 7 is `111`, which means x^2 + x + 1.

```python
a, b = field(7), field(9)
print("a + b =", (a + b).value)
print("a - b =", (a - b).value)
print("a * b =", (a * b).value)
print("a / b =", (a / b).value)
print("a / b * b == a:", a / b * b == a)
```

```text
a + b = 14
a - b = 14
a * b = 63
a / b = 244
a / b * b == a: True
```

These are not the usual integer results:

- **Addition is XOR**, bit by bit: `0111 ^ 1001 = 1110`, which is 14. Every element is its own opposite, so subtraction is the same operation.
- **Multiplication** multiplies the two polynomials and keeps the remainder modulo the primitive polynomial.
- **Division** multiplies by the inverse, `b.inv()`. Zero has no inverse and raises a `ValueError`.

`.value` gives the plain integer back.

## Logarithms and orders

The primitive element `alpha` is the element 2, or simply "x". Its powers go through every nonzero element before they return to 1, so any nonzero element can be written as a power of `alpha`. That exponent is its logarithm.

```python
alpha = field.alpha
print("alpha^8 =", (alpha**8).value)
print("log(29) =", field(29).log())
print("order of alpha   =", alpha.multiplicative_order())
print("order of alpha^3 =", (alpha**3).multiplicative_order())
```

```text
alpha^8 = 29
log(29) = 8
order of alpha   = 255
order of alpha^3 = 85
```

The first line shows the primitive polynomial at work. As x^8 + x^4 + x^3 + x^2 + 1 = 0, x^8 equals x^4 + x^3 + x^2 + 1, which is `0001 1101`, or 29.

## Minimal polynomials

The minimal polynomial of an element is the smallest polynomial with *binary* coefficients that has it as a root. They are the building blocks of [BCH codes](codes.md#bch): the generator polynomial of a BCH code is the product of the distinct minimal polynomials of a few consecutive powers of `alpha`.

```python
first = alpha.minimal_polynomial()
third = (alpha**3).minimal_polynomial()
print("alpha:  ", first)
print("alpha^3:", third)
print("product:", first * third)
print("same as BCH(255, t=2):", first * third == fb.BCHCode(255, 2).generator_poly)
```

```text
alpha:   x^8 + x^4 + x^3 + x^2 + 1
alpha^3: x^8 + x^6 + x^5 + x^4 + x^2 + x + 1
product: x^16 + x^14 + x^13 + x^11 + x^10 + x^9 + x^8 + x^6 + x^5 + x + 1
same as BCH(255, t=2): True
```

## Whole arrays at once

For many values, use the methods of the field. They take integers or integer arrays, follow NumPy broadcasting, and return plain integers instead of elements.

```python
print("add:", field.add([1, 2, 3], 7))
print("mul:", field.mul([1, 2, 3], 7))
print("div:", field.div([7, 8], 9))
print("pow:", field.pow(2, [7, 8]))
print("log:", field.log([1, 2, 29]))
```

```text
add: [6 5 4]
mul: [ 7 14  9]
div: [244 156]
pow: [128  29]
log: [0 1 8]
```
