#!/usr/bin/env python3
"""Turns benchmark CSV files into Markdown tables.

    python3 scripts/make_tables.py results/l4.csv results/t4.csv
"""
import argparse
import csv
from collections import defaultdict

BASELINES = [
    ("liu2021", "Liu 2021"),
    ("cusparse-compact-alg2", "cuSPARSE ALG2, compact"),
    ("cusparse-compact-alg1", "cuSPARSE ALG1, compact"),
]


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--block", type=int, default=128)
    a = ap.parse_args()

    runs = defaultdict(dict)  # (gpu, matrix) -> version -> row
    for path in a.csv:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if int(row["block"]) == a.block:
                    runs[row["gpu"], row["matrix"]][row["version"]] = row
    if not runs:
        raise SystemExit(f"No results with block {a.block}")

    def ms(run, version, column="median_ms"):
        return float(run[version][column])

    print(f"### Speedup of Dandelion, {a.block} threads per block\n")
    print("Median times, with the fastest runs in brackets.\n")
    rows = []
    for (gpu, matrix), run in runs.items():
        cells = [gpu, matrix, f"{ms(run, 'dandelion'):.3f} ms"]
        for version, _ in BASELINES:
            median = ms(run, version) / ms(run, "dandelion")
            fastest = ms(run, version, "min_ms") / ms(run, "dandelion", "min_ms")
            cells.append(f"{median:.2f}x ({fastest:.2f}x)")
        rows.append(cells)
    print(table(["GPU", "Matrix", "Dandelion"] + [name for _, name in BASELINES], rows))

    print("\nRead bandwidth is the data a version needs, divided by its time, as a share of the")
    print("measured memory bandwidth. Above 100% means that the data came partly from the cache.")

    for (gpu, matrix), run in runs.items():
        print(f"\n### {gpu}, {matrix}\n")
        rows = [
            [
                f"`{name}`",
                r["median_ms"],
                f"{ms(run, 'liu2021') / float(r['median_ms']):.2f}x",
                f"{100 * float(r['megabytes']) / float(r['median_ms']) / float(r['read_bandwidth_gbs']):.0f}%",
                r["max_error"],
                r["repeatable"],
            ]
            for name, r in run.items()
        ]
        print(table(["Version", "Median ms", "vs Liu 2021", "Read bandwidth", "Max error", "Repeatable"], rows))


if __name__ == "__main__":
    main()
