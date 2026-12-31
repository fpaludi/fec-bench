# fec-bench

Forward error correction codes in C++20 with Python bindings. Clarity comes before speed, and the mathematics must be correct.

## Checks

Run these before you open a pull request:

```bash
scripts/lint.sh    # --fix applies the automatic fixes
uv run pytest
cmake -S . -B build/cpp -G Ninja -DFEC_BENCH_BUILD_PYTHON=OFF -DFEC_BENCH_BUILD_TESTS=ON && cmake --build build/cpp && ctest --test-dir build/cpp
```

Run Python through `uv run`, which rebuilds the extension when a C++ file has changed. `.venv/bin/python` can test an old build.

## Rules

- Names explain themselves, in the public interface too: `codeword_length`, not `n`. Variables have at least three letters in Python as well, where no linter checks it.
- Read `tests/AGENTS.md` before you write or change a test.
- Every new code goes in `CODES` in `tests/python/test_error_correction.py`, for its end-to-end tests, and in `every_code` in `tests/cpp/test_every_code.cpp`.
- The examples in `docs/` show real output. When a change affects them, run them again and update the output.
- LDPC is planned for later and product codes (TPC) are on hold. Do not start either unless asked.
- The repository is public. Commit with a GitHub no-reply address.
