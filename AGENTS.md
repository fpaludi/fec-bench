# fec-bench

Forward error correction codes in C++20, with Python bindings (pybind11) and BER vs SNR sweeps. Clarity comes before speed, and the mathematics must be correct.

`README.md` has the feature list, the layout, and the conventions for symbol order, field elements, SNR, LLR sign and first root. Read its Conventions section before you change anything that touches those.

## Commands

```bash
uv sync                                                  # set up a new checkout or worktree
uv run pytest                                            # all Python tests
uv run pytest tests/python/test_sweep.py                 # one file
scripts/lint.sh                                          # check only, same as CI
scripts/lint.sh --fix                                    # apply the formatters and automatic fixes

cmake -S . -B build/cpp -G Ninja -DFEC_BENCH_BUILD_PYTHON=OFF -DFEC_BENCH_BUILD_TESTS=ON
cmake --build build/cpp
ctest --test-dir build/cpp --output-on-failure           # all C++ tests
build/cpp/fec_bench_tests --gtest_filter='*BCH*'         # some C++ tests
```

Before you open a pull request, run `scripts/lint.sh` and the Python tests, and also the C++ tests if you changed C++.

Run Python through `uv run`, which rebuilds the extension when a C++ file has changed. Calling `.venv/bin/python` directly can test an old build.

## Design

- Field arithmetic stays in `GaloisField`, `GFElement`, `GFPoly` and `GFMatrix`. Codes use those types and do not have their own arithmetic.
- Codes derive from `BlockCode`. Extend the closest class: `ReedSolomonCode` is a `BCHCode`, which is a `CyclicCode`, which is a `LinearBlockCode`. A soft decoder overrides `decode_llr`.
- The simulator shares one code object between threads, so the methods of a code must be safe to call concurrently. `LinearBlockCode` builds its matrices on first use, each behind a `std::once_flag`.
- A sweep gives the same result for the same seed with any number of threads. Keep it that way when you change the simulator.
- BER plots leave out the points without errors on purpose. Do not add markers for them. FER plots do show their upper limit.
- LDPC is planned for later and product codes (TPC) are on hold. Do not start either unless asked.

## Style

- Names explain themselves, in the public interface too: `codeword_length`, not `n`. Variables and parameters have at least three letters, loop counters included. clang-tidy checks this in C++, but nothing checks it in Python.
- Public methods have Google-style docstrings in Python, and Doxygen `///` comments with `@param`, `@return` and `@throws` in the C++ headers. The bindings need their own Python docstrings, which `tests/python/test_docstrings.py` checks.

## Adding a code

1. Add the header in `include/fec_bench` and the source in `src`. List the source in `CMakeLists.txt`, which does not glob; the same goes for a new file in `tests/cpp`.
2. Bind it in `python/bindings.cpp`, and export it in `python/fec_bench/__init__.py`, both in the import and in `__all__`.
3. Add it to `CODES` in `tests/python/test_error_correction.py`, which gives it at least five end-to-end tests. Write the number of correctable errors by hand. Reading it from the code would hide a wrong value.
4. Add GoogleTest cases in `tests/cpp`. Where possible, compare with an independent reference, such as a published generator polynomial or the `galois` package.
5. Add it to the table in `README.md` and to `docs/codes.md`.

## Guides

The examples in `docs/` show real output. When you change the public interface or what it returns, update the guides that use it, and run their examples to get the new output.

## Git

- Work on a branch and open a pull request into `main`. CI runs only on pull requests into `main`, not on pushes.
- Leave tool attribution and co-author lines out of commits and pull requests.
- The repository is public. Commit with a GitHub no-reply address, and check `git config user.email` first.
- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`. CI installs with `--locked`.
