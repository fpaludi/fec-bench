# fec-bench

Forward error correction codes in C++20 with Python interfaces, and the link around them: mappers, soft and hard demappers, a Gaussian channel, and BER vs SNR sweeps.

| Code | Class | Decoder |
|---|---|---|
| Any linear code, from a generator or parity-check matrix | `LinearBlockCode` | Syndrome table |
| Any cyclic code, from a generator polynomial | `CyclicCode` | Syndrome table |
| Hamming | `HammingCode` | Syndrome as error position |
| Binary BCH | `BCHCode` | Berlekamp-Massey, Chien |
| Reed-Solomon | `ReedSolomonCode` | Berlekamp-Massey, Chien, Forney |
| Shortened and extended versions | `ShortenedCode`, `ExtendedCode` | The base code's |

Not included yet: LDPC, product codes (TPC), Reed-Solomon erasures. A soft decoder plugs in by overriding `BlockCode::decode_llr`.

## Contents

- [Start](#start)
- [Guides](#guides)
- [Results](#results)
- [Conventions](#conventions)
- [Layout](#layout)
- [Tests](#tests)
- [Style](#style)

## Start

```bash
uv sync
```

Encode a batch of messages, flip a bit in each codeword, and decode:

```python
import numpy as np
import fec_bench as fb

bch = fb.BCHCode(255, correctable_errors=2)
messages = np.random.randint(0, 2, (1000, bch.message_length))
words = bch.encode(messages)
words[:, 5] ^= 1
result = bch.decode(words)
assert np.array_equal(result.message, messages)
```

Measure its BER over QPSK, and plot it:

```python
sweep = fb.sweep(bch, fb.QPSK(), np.arange(3, 9, 0.5))
sweep.to_csv("results/bch.csv")
fb.plot_ber(sweep).figure.savefig("results/bch.png")
```

## Guides

Each guide goes step by step, with examples and their output.

1. [Finite fields](docs/finite-fields.md): elements, logarithms and minimal polynomials.
2. [Codes](docs/codes.md): encode and decode, what happens with too many errors, and how to choose and build each code.
3. [Polynomials and matrices](docs/polynomials-and-matrices.md): look inside a code, or define one from its generator polynomial or matrix.
4. [BER sweeps](docs/ber-sweeps.md): simulate a link, measure the coding gain, plot, and read the results.
5. [Sweep results](docs/sweep-results.md): four codes compared over QPSK and 16-QAM.

## Results

[![Post-FEC BER against Eb/N0 of four codes, over QPSK and 16-QAM](docs/sweeps/ber.png)](docs/sweep-results.md)

[Sweep results](docs/sweep-results.md) has the coding gains, how to read them, and the command to reproduce them.

## Conventions

- **Order.** Codewords and polynomial coefficients go from the highest degree down. Codes are systematic, message first and parity last. Symbols become bits most significant bit first.
- **Field elements.** Bit *i* of the integer is the coefficient of *x^i*.
- **SNR.** The channel takes Es/N0, with Es = 1 and N0 the total noise variance over I and Q. Sweeps use Eb/N0 per *information* bit unless told otherwise, so the rate loss is included: Es/N0 = Eb/N0 · R · (bits per modulation symbol).
- **LLR.** log(P(first_root=0) / P(first_root=1)): positive means 0. Exact and max-log are available.
- **First root.** BCH and Reed-Solomon use `first_root=1` by default. Many standards, such as G.709 and IEEE 802.3, use 0.

## Layout

```
include/fec_bench, src    C++ core
python/bindings.cpp       pybind11 module
python/fec_bench          sweep, theory and plots
docs                      guides and sweep results
examples                  comparison of four codes
tests/cpp, tests/python   GoogleTest and pytest
```

## Tests

```bash
uv run pytest
```

```bash
cmake -S . -B build/cpp -G Ninja -DFEC_BENCH_BUILD_PYTHON=OFF -DFEC_BENCH_BUILD_TESTS=ON && cmake --build build/cpp && ctest --test-dir build/cpp
```

They check the codes against published generator polynomials and the independent [`galois`](https://github.com/mhostetter/galois) package, and simulated error rates against closed forms.

## Style

```bash
scripts/lint.sh --fix
```

C++ follows the Google style through clang-format and clang-tidy, and Python uses ruff. Both use 100 columns. Without `--fix` the script only checks, as CI does. clang-tidy rejects C++ variables shorter than three letters.

Public methods are documented with Google-style docstrings in Python, so `help(fb.BCHCode)` works for the C++ classes too, and with Doxygen comments (`@param`, `@return`, `@throws`) in the C++ headers.
