#!/usr/bin/env python3
"""Builds one dose matrix from CORT beam files and saves it for the benchmark.

    python3 scripts/prepare_matrix.py --cort data/TG119 --out data/tg119.bin
    python3 scripts/prepare_matrix.py --cort data/PROSTATE --max-beams 20 --out data/prostate20.bin

A synthetic matrix needs no download:
    python3 scripts/prepare_matrix.py --synthetic --out data/synthetic.bin
"""
import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

warnings.filterwarnings("ignore", category=DeprecationWarning)

MAGIC = 0x4C495531  # must match benchmark/problem.h


def beam_key(path):
    """Sort beams by gantry angle, then couch angle (numerically)."""
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", path.stem)]


def load_cort(folder, max_beams):
    files = sorted(Path(folder).rglob("Gantry*_D.mat"), key=beam_key)
    if not files:
        raise SystemExit(f"No Gantry*_D.mat files found under {folder}")
    if max_beams and max_beams < len(files):
        # Spread the chosen beams evenly over all angles.
        pick = np.linspace(0, len(files), max_beams, endpoint=False).astype(int)
        files = [files[i] for i in pick]
    beams = []
    for f in files:
        d = sp.csc_matrix(scipy.io.loadmat(f)["D"])
        print(f"  {f.name}: {d.shape[0]} x {d.shape[1]}, {d.nnz} nonzeros")
        beams.append(d)
    return sp.hstack(beams, format="csr")


def make_synthetic(rows, cols, seed):
    """Irregular matrix: about 70% empty rows, uneven row lengths, clustered columns."""
    rng = np.random.default_rng(seed)
    length = np.exp(rng.normal(4.5, 1.2, rows)).astype(np.int64)
    length = np.clip(length, 1, cols)
    length[rng.random(rows) < 0.7] = 0
    row_ptr = np.concatenate([[0], np.cumsum(length)])
    start = (rng.random(rows) * (cols - length + 1)).astype(np.int64)
    offset = np.arange(row_ptr[-1]) - np.repeat(row_ptr[:-1], length)
    col = np.repeat(start, length) + offset
    val = np.exp(rng.normal(-9.0, 2.0, row_ptr[-1]))
    return sp.csr_matrix((val, col, row_ptr), shape=(rows, cols))


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cort")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--max-beams", type=int, default=0)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--cols", type=int, default=5_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--expect-nonzeros", type=int, help="stop if the count is different")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.cort:
        A = load_cort(a.cort, a.max_beams)
    else:
        A = make_synthetic(a.rows, a.cols, a.seed)
    A = A.astype(np.float64)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    if A.nnz == 0:
        raise SystemExit("The matrix has no nonzeros")
    if A.nnz >= 2**31:
        raise SystemExit("Too many nonzeros for 32-bit row pointers; use fewer beams")

    if a.expect_nonzeros is not None and A.nnz != a.expect_nonzeros:
        raise SystemExit(f"Expected {a.expect_nonzeros} nonzeros, found {A.nnz}")

    # ---- statistics ------------------------------------------------------
    length = np.diff(A.indptr)
    filled = length[length > 0]
    mag = np.abs(A.data)
    print(f"\nSize: {A.shape[0]} rows x {A.shape[1]} columns, {A.nnz} nonzeros")
    print(f"Density: {100 * A.nnz / (A.shape[0] * A.shape[1]):.3f}%")
    print(f"Column indices fit in 16 bits: {A.shape[1] <= 65536}")
    print(f"Empty rows: {np.sum(length == 0)} ({100 * np.mean(length == 0):.1f}%)")
    q = np.percentile(filled, [0, 25, 50, 75, 95, 100]).astype(int)
    print(f"Nonzeros per non-empty row: min {q[0]}, 25% {q[1]}, median {q[2]}, "
          f"75% {q[3]}, 95% {q[4]}, max {q[5]}")
    print(f"Non-empty rows shorter than 32: {100 * np.mean(filled < 32):.1f}%")
    print(f"Values: smallest {mag.min():.3e}, largest {mag.max():.3e}, "
          f"ratio {mag.min() / mag.max():.1e}")

    # ---- convert to 16-bit values ----------------------------------------
    # Dose values can be tiny, and 16-bit floats lose accuracy below 6.1e-5.
    # Multiply by a power of two first. This is exact, and is undone later.
    scale = 2.0 ** np.floor(np.log2(32768.0 / mag.max()))
    val16 = (A.data * scale).astype(np.float16)
    print(f"\nScale factor: 2^{int(np.log2(scale))}")
    print(f"Nonzeros that became zero in 16 bits: {np.sum(val16 == 0)}")

    x = np.random.default_rng(a.seed + 1).random(A.shape[1])
    y_full = A @ x
    y_16 = sp.csr_matrix((val16.astype(np.float64), A.indices, A.indptr),
                         shape=A.shape) @ x / scale
    err = np.max(np.abs(y_16 - y_full)) / np.max(np.abs(y_full))
    print(f"Largest dose error from 16-bit values: {err:.2e} of the maximum dose")

    with open(a.out, "wb") as f:
        np.array([MAGIC, A.shape[0], A.shape[1], A.nnz], dtype=np.int64).tofile(f)
        np.array([scale], dtype=np.float64).tofile(f)
        A.indptr.astype(np.int32).tofile(f)
        A.indices.astype(np.int32).tofile(f)
        val16.tofile(f)
        x.tofile(f)
    print(f"Saved {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
