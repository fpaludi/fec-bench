#!/usr/bin/env bash
# Format and lint the C++ and Python code. Needs uv, cmake and a C++20 compiler.
#   scripts/lint.sh        check only, as CI does
#   scripts/lint.sh --fix  apply the formatters and the automatic fixes
set -euo pipefail
cd "$(dirname "$0")/.."

format=(uvx clang-format@23.1.8)
tidy=(uvx clang-tidy@23.1.8 -p build/lint --quiet)
ruff=(uvx ruff@0.17.2)

mapfile -t files < <(git ls-files --cached --others --exclude-standard '*.cpp' '*.hpp')
mapfile -t sources < <(printf '%s\n' "${files[@]}" | grep '\.cpp$')

# clang-tidy needs the compiler flags of every file, bindings and tests included.
cmake -S . -B build/lint -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DFEC_BENCH_BUILD_TESTS=ON -DFEC_BENCH_BUILD_PYTHON=ON \
  -DPython_EXECUTABLE="$(uv python find)" \
  -Dpybind11_DIR="$(uvx --from pybind11 pybind11-config --cmakedir)" >/dev/null

if [[ "${1:-}" == "--fix" ]]; then
  "${ruff[@]}" check --fix --exit-zero --quiet
  "${ruff[@]}" format --quiet
  "${tidy[@]}" --fix "${sources[@]}" || true  # one at a time: they share headers
  "${format[@]}" -i "${files[@]}"
else
  "${ruff[@]}" check
  "${ruff[@]}" format --check
  "${format[@]}" --dry-run --Werror "${files[@]}"
  printf '%s\0' "${sources[@]}" | xargs -0 -n 1 -P "$(nproc)" "${tidy[@]}"
fi
