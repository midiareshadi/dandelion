#!/usr/bin/env bash
# Builds everything in build/ and runs the tests.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
for tool in cmake nvcc; do
  if ! command -v "$tool" > /dev/null; then
    echo "Error: $tool not found. Install CMake 3.20+ and the CUDA Toolkit 12+, and add them to PATH." >&2
    exit 1
  fi
done
# Makes g++ use the system linker. Without this, a linker from Conda can be
# picked up, and linking fails with "undefined reference ... GLIBC_PRIVATE".
export COMPILER_PATH="${COMPILER_PATH:-/usr/bin}"
# Start again if the compiler changed since the last build.
nvcc_path=$(command -v nvcc)
if [ -f build/nvcc_path ] && [ "$(cat build/nvcc_path)" != "$nvcc_path" ]; then
  rm -rf build
fi
cmake -S . -B build
echo "$nvcc_path" > build/nvcc_path
cmake --build build --parallel
ctest --test-dir build --output-on-failure
