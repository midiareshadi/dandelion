#!/usr/bin/env bash
# Everything in one command: build, test, download, benchmark, tables.
# Usage: scripts/reproduce.sh NAME        (for example l4 or t4)
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?Usage: scripts/reproduce.sh NAME}
scripts/build.sh
scripts/download_data.sh
scripts/run_benchmarks.sh "$name"
python3 scripts/make_tables.py "results/$name.csv"
