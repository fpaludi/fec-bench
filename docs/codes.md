# Codes

[Back to the README](../README.md) · Previous: [Finite fields](finite-fields.md) · Next: [Polynomials and matrices](polynomials-and-matrices.md)

A block code takes a message of *k* symbols and adds *n - k* parity symbols, for a codeword of *n*. The decoder uses the redundancy to repair up to *t* wrong symbols. Every code here has the same interface, so what you learn with one works with the rest.

- [Encode and decode](#encode-and-decode)
- [What happens beyond t errors](#what-happens-beyond-t-errors)
- [The codes](#the-codes)
  - [Hamming](#hamming)
  - [BCH](#bch)
  - [Reed-Solomon](#reed-solomon)
  - [Shortened codes](#shortened-codes)
  - [Extended codes](#extended-codes)

## Encode and decode

This BCH code sends 239 message bits in codewords of 255, and corrects any 2 wrong bits:

```python
import numpy as np
import fec_bench as fb

bch = fb.BCHCode(255, correctable_errors=2)
print(bch.name)
print("n =", bch.codeword_length)
print("k =", bch.message_length)
print("rate =", round(bch.rate, 4))
```

```text
BCH(255,239,t=2)
n = 255
k = 239
rate = 0.9373
```

`encode` takes one message of shape `(k,)` or a batch of shape `(frames, k)`. A batch is one call, so prefer it to a Python loop.

```python
rng = np.random.default_rng(1)
messages = rng.integers(0, 2, (1000, bch.message_length))
words = bch.encode(messages)
print(words.shape)
print("starts with the message:", np.array_equal(words[:, :239], messages))
```

```text
(1000, 255)
starts with the message: True
```

Now flip one bit in every codeword and decode:

```python
received = words.copy()
received[:, 5] ^= 1
result = bch.decode(received)
print("all recovered:", np.array_equal(result.message, messages))
print("corrected per frame:", result.corrected[:5], "...")
print("all successful:", result.success.all())
```

```text
all recovered: True
corrected per frame: [1 1 1 1 1] ...
all successful: True
```

The result has five attributes. For a batch, each one has an entry per frame.

| Attribute | Meaning |
|---|---|
| `message` | The decoded message |
| `codeword` | The corrected codeword, or the received word if decoding failed |
| `corrected` | How many symbols the decoder changed |
| `success` | `False` if the decoder found a word that it cannot correct |
| `syndrome` | The syndrome of `codeword`, *n - k* symbols: all zero if it is a valid codeword |

Inputs must be integers or booleans. Floats raise a `TypeError`, and wrong shapes or symbols outside the field raise a `ValueError`.

`decode_llr` takes soft values instead, one per bit. The present codes use only their signs, so it gives the same result as `decode` on hard decisions.

## What happens beyond t errors

`success=True` means that the decoder reached a valid codeword, not that it is the right one. With more than *t* errors, the received word can be closer to another codeword. This counts both cases for the same BCH code, over 1000 random frames:

```python
for errors in (2, 3, 4):
    received = words.copy()
    for frame in received:
        frame[rng.choice(255, errors, replace=False)] ^= 1
    result = bch.decode(received)
    right = np.all(result.message == messages, axis=1)
    print(
        f"{errors} errors:",
        f"{right.sum()} right,",
        f"{np.sum(~result.success)} reported as failed,",
        f"{np.sum(result.success & ~right)} wrong but reported as good",
    )
```

```text
2 errors: 1000 right, 0 reported as failed, 0 wrong but reported as good
3 errors: 0 right, 495 reported as failed, 505 wrong but reported as good
4 errors: 0 right, 505 reported as failed, 495 wrong but reported as good
```

With *t* = 2, about half of the uncorrectable words go unnoticed. Codes that correct more errors, such as the Reed-Solomon codes below, miss far fewer. At the other end, `HammingCode`, `CyclicCode` and `LinearBlockCode` always move to a nearby codeword, so their `success` is always `True`. In a sweep, `undetected_errors` counts these frames.

`syndrome` is computed from the decoded word and the parity-check matrix, so it checks the decoder independently. With the present codes it is all zero exactly when `success` is `True`, and it has the same limit: a wrong but valid codeword also gives zero. If decoding fails, `codeword` is the received word, so `syndrome` is not zero. `code.syndrome(received)` gives the syndrome before decoding, which is not zero when the received word has detectable errors.

## The codes

### Hamming

`HammingCode(r)` has length 2^r - 1 and *r* parity bits, and corrects one error. It is the simplest and the lightest to decode: the syndrome directly names the wrong position.

```python
hamming = fb.HammingCode(3)
word = hamming.encode([1, 0, 1, 1])
word[2] ^= 1
print(hamming.name, hamming.decode(word).message)
```

```text
Hamming(7,4) [1 0 1 1]
```

### BCH

`BCHCode(n, t)` is binary and corrects *t* errors of your choice, at the cost of more parity. *n* must be odd. The most common lengths are 2^m - 1.

```python
for errors in (1, 2, 3, 5):
    print(fb.BCHCode(255, errors).name)
```

```text
BCH(255,247,t=1)
BCH(255,239,t=2)
BCH(255,231,t=3)
BCH(255,215,t=5)
```

Two options fix which code you get, and both ends of a link must agree on them:

- `primitive_poly`: the polynomial of the field where the roots live, see [Finite fields](finite-fields.md#create-a-field).
- `first_root`: the exponent of the first root of the generator polynomial, 1 by default.

### Reed-Solomon

`ReedSolomonCode(n, k)` works on symbols of *m* bits instead of bits, and corrects (n - k) / 2 wrong *symbols*, rounded down. A symbol counts as one error whether one or all of its bits are wrong, so these codes are good against bursts.

```python
# ITU-T G.709: 8-bit symbols and first root alpha^0
rs = fb.ReedSolomonCode(255, 239, field=fb.GaloisField(8, 0x11D), first_root=0)
print(rs.name, "corrects", rs.correctable_errors, "symbols of", rs.bits_per_symbol, "bits")

message = rng.integers(0, 256, rs.message_length)
word = rs.encode(message)
word[100:108] ^= 0xFF  # a burst of 64 wrong bits
result = rs.decode(word)
print("recovered:", np.array_equal(result.message, message), "- corrected", result.corrected)
```

```text
RS(255,239) corrects 8 symbols of 8 bits
recovered: True - corrected 8
```

The default is `first_root=1`, but many standards, such as G.709 and IEEE 802.3, use 0.

### Shortened codes

The natural length of a code is often not the one you need. `ShortenedCode(base, s)` drops the first *s* message symbols, which gives an (n - s, k - s) code that corrects the same number of errors. This is the "KP4" code of IEEE 802.3:

```python
kp4 = fb.ShortenedCode(
    fb.ReedSolomonCode(1023, 993, field=fb.GaloisField(10, 0x409), first_root=0), 479
)
print(kp4.name)
print("n =", kp4.codeword_length, " k =", kp4.message_length, " t =", kp4.correctable_errors)
```

```text
Shortened RS(1023,993) -> (544,514)
n = 544  k = 514  t = 15
```

### Extended codes

`ExtendedCode(base)` appends one overall parity symbol. It corrects as many errors as the base code. If that code is binary with odd distance, it also detects one more, which the base code would have "corrected" into a wrong message:

```python
extended = fb.ExtendedCode(fb.HammingCode(3))
for code in (fb.HammingCode(3), extended):
    word = code.encode([1, 0, 1, 1])
    word[[0, 1]] ^= 1  # two errors, one too many
    print(code.name, "- success:", code.decode(word).success)
```

```text
Hamming(7,4) - success: True
Extended Hamming(7,4) -> (8,4) - success: False
```

The wrappers nest: `fb.ExtendedCode(fb.ShortenedCode(fb.BCHCode(63, 2), 10))` is a (54, 41) code.
