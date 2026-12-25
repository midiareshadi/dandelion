#!/usr/bin/env bash
# Downloads CORT cases from GigaDB and builds the benchmark matrices in data/.
# Usage: scripts/download_data.sh [tg119] [prostate20] [liver]    (default: all)
#
# Data: Craft et al., GigaScience 2014, https://doi.org/10.5524/100110
# Downloads: TG119 25 MB, liver 0.6 GB, prostate 1.9 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100110
mkdir -p data
[ $# -gt 0 ] || set -- tg119 prostate20 liver

for matrix in "$@"; do
  case $matrix in
    tg119)      case=TG119    beams=0  nonzeros=5731399 ;;
    prostate20) case=PROSTATE beams=20 nonzeros=47473395 ;;
    liver)      case=LIVER    beams=0  nonzeros=104164216 ;;
    *) echo "Unknown matrix: $matrix (use tg119, prostate20 or liver)" >&2; exit 1 ;;
  esac
  if [ -f "data/$matrix.bin" ]; then
    echo "data/$matrix.bin already exists"
    continue
  fi
  if [ ! -d "data/$case" ]; then
    echo "Downloading $case"
    curl -fL --retry 3 -o "data/$case.zip" "$URL/$case.zip"
    python3 -m zipfile -e "data/$case.zip" "data/$case.part"
    mv "data/$case.part" "data/$case"
    rm "data/$case.zip"
  fi
  # Write to a temporary name, so a stopped run never leaves a broken matrix.
  python3 scripts/prepare_matrix.py --cort "data/$case" --max-beams $beams \
    --expect-nonzeros $nonzeros --out "data/$matrix.tmp"
  mv "data/$matrix.tmp" "data/$matrix.bin"
done
