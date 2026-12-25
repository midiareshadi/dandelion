#!/usr/bin/env bash
# Runs the benchmark on every matrix and saves the results.
# Usage: scripts/run_benchmarks.sh NAME [matrix ...]
# Example: scripts/run_benchmarks.sh l4
# Writes results/NAME.txt (full output) and results/NAME.csv (for make_tables.py).
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?Usage: scripts/run_benchmarks.sh NAME [matrix ...]}
shift
[ $# -gt 0 ] || set -- tg119 prostate20 liver
source scripts/common.sh

for matrix in "$@"; do
  [ -f "data/$matrix.bin" ] || { echo "Missing data/$matrix.bin, run scripts/download_data.sh" >&2; exit 1; }
done
mkdir -p results
rm -f "results/$name.csv"
{
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,ecc.mode.current,power.limit --format=csv
  for matrix in "$@"; do
    for block in 128 512; do
      printf '\n=== %s, block %s ===\n' "$matrix" "$block"
      build/benchmark "data/$matrix.bin" --block "$block" --csv "results/$name.csv"
    done
  done
} 2>&1 | tee "results/$name.txt"
