# fec-bench

Forward error correction codes in C++20 with Python interfaces, and the link around them: mappers, soft and hard demappers, a Gaussian channel, and BER vs SNR sweeps.

The code lands in layers, each one with its tests:

1. Galois fields GF(2^m), polynomials and matrices
2. Linear, Hamming and cyclic codes
3. BCH and Reed-Solomon codes, shortened and extended versions
4. QPSK and 16-QAM, AWGN channel, Monte Carlo simulator
5. Python bindings
6. SNR sweeps and BER plots

## Style

```bash
scripts/lint.sh --fix
```

C++ follows the Google style through clang-format and clang-tidy, and Python uses ruff. Both use 100 columns. Without `--fix` the script only checks, as CI does. clang-tidy rejects C++ variables shorter than three letters.

Public methods are documented with Google-style docstrings in Python, so `help(fb.BCHCode)` works for the C++ classes too, and with Doxygen comments (`@param`, `@return`, `@throws`) in the C++ headers.
