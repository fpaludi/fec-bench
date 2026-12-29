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

## Start

```bash
uv sync
```

```python
import numpy as np
import fec_bench as fb

# Field arithmetic
field = fb.GaloisField(8, 0x11D)  # primitive polynomial as a bit mask
alpha = field.alpha
alpha**8, field(7) / field(9), field(29).log(), (alpha**3).minimal_polynomial()

# Codes
bch = fb.BCHCode(255, correctable_errors=2)
bch.generator_poly, bch.generator_matrix, bch.parity_check_matrix
word = bch.encode(np.random.randint(0, 2, (1000, bch.message_length)))  # one message or a batch
word[:, 5] ^= 1
result = bch.decode(word)  # .message .codeword .corrected .success

# From polynomials and matrices
fb.CyclicCode(7, 0b1011)  # x^3 + x + 1
fb.CyclicCode.generator_matrix_from_poly(7, 0b1011, systematic=False)
fb.LinearBlockCode.from_parity_check([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1]])

# BER vs Eb/N0
sweep = fb.sweep(bch, fb.QPSK(), np.arange(3, 9, 0.5), min_frame_errors=200, seed=1)
sweep.net_coding_gain(1e-5)
sweep.to_csv("results/bch.csv")
fb.plot_ber(sweep, pre_fec=True).figure.savefig("results/bch.png")
```

`examples/ber_sweep.py` compares four codes over both modulations.

## Conventions

- **Order.** Codewords and polynomial coefficients go from the highest degree down. Codes are systematic, message first and parity last. Symbols become bits most significant bit first.
- **Field elements.** Bit *i* of the integer is the coefficient of *x^i*.
- **SNR.** The channel takes Es/N0, with Es = 1 and N0 the total noise variance over I and Q. Sweeps use Eb/N0 per *information* bit unless told otherwise, so the rate loss is included: Es/N0 = Eb/N0 · R · (bits per modulation symbol).
- **LLR.** log(P(first_root=0) / P(first_root=1)): positive means 0. Exact and max-log are available.
- **First root.** BCH and Reed-Solomon use `first_root=1` by default. Many standards, such as G.709 and IEEE 802.3, use 0.

## Reading the results

- A point stops at `min_frame_errors` wrong frames or `max_info_bits`, whichever comes first.
- Results depend on `seed` and not on the number of threads.
- Whiskers are 95% intervals. For the post-FEC BER they are computed between frames, as errors come in bursts after decoding.
- Points without errors are not drawn in BER plots, but they stay in the CSV. FER plots show them as a hollow triangle at their 95% upper limit: a bound, not a measurement.
- `undetected_errors` counts wrong frames that the decoder reported as good.
- The present codes decode hard decisions, so `demapper="llr"` gives the same BER as `"hard"`.

## Layout

```
include/fec_bench, src    C++ core
python/bindings.cpp       pybind11 module
python/fec_bench          sweep, theory and plots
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
