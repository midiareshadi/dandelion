# Dandelion

*A small attempt to bring a touch of colour to the lives of those whose worlds have turned grey.*

<p align="center">
  <img src="assets/dandelion-matrix-dark.png" width="640" alt="A dandelion drawn as a sparse matrix: a grey flower head, with seeds that turn to colour as they fly away">
  <br>
  <sub>A 128 × 256 sparse matrix depicting a dandelion. Black cells are zeros; coloured cells hold numbers. Every number matters.</sub>
</p>

This research presents a fast, repeatable GPU kernel for radiotherapy dose calculation.

To plan a radiation treatment, software calculates the dose in the patient again
and again, until it finds a good plan. Each time, it multiplies a large sparse
matrix by a vector: `dose = A * x`. Dandelion speeds up this product on GPUs with
few 64-bit floating-point (FP64) units, such as the NVIDIA L4 and T4. I chose these two GPUs because they are relatively affordable and easy to access,
so more people can repeat and build on this work.

- **1.9x to 2.3x faster** than the repeatable algorithm in NVIDIA's cuSPARSE library
- **2.0x to 2.4x faster** than my version of the kernel from [Liu et al. 2021][liu]
- **Repeatable:** the same input gives the same bits on every run
- **Accurate:** 64-bit arithmetic, with 16-bit matrix values as in Liu et al.

> [!WARNING]
> **Not for clinical use.** Dandelion is research code, not a medical device, and must
> not be used to plan treatments.

## Results

Median time of 1000 products on patient data from the public [CORT dataset][cort],
with 128 threads per block:

| GPU | Matrix | Dandelion | vs Liu 2021 | vs cuSPARSE ALG2 (repeatable) | vs cuSPARSE ALG1 (not repeatable) |
|---|---|---|---|---|---|
| L4 | prostate | 0.917 ms | 2.03x | 1.91x | 1.87x |
| L4 | liver | 1.978 ms | 2.30x | 2.04x | 2.02x |
| T4 | prostate | 1.386 ms | 2.37x | 2.27x | 2.01x |
| T4 | liver | 3.293 ms | 2.35x | 2.23x | 1.97x |

**How to read this table:**

- **cuSPARSE gets its faster setup.** In these matrices, more than 80% of the rows
  contain only zeros (empty rows). I leave these rows out before calling cuSPARSE,
  because it runs faster that way. The dose does not change, because the result of
  such a row is always zero.
- **T4 times are less stable.** On the L4, the median time is less than 1% above the
  fastest run. On the T4, it is 11% to 14% above it.

The matrices:

| Matrix | Rows | Non-empty rows | Columns | Nonzeros |
|---|---|---|---|---|
| prostate (20 of 180 beams) | 3,047,040 | 504,447 | 2,834 | 47,473,395 |
| liver (56 beams) | 7,910,952 | 964,162 | 3,678 | 104,164,216 |
| TG119 (test phantom) | 3,597,681 | 311,662 | 418 | 5,731,399 |

TG119 is not in the first table because it is small enough to fit in the cache of
the L4. All results, for 17 versions of the kernel, are in [`results/`](results).

## Quick start

You need Linux, an NVIDIA GPU, the CUDA Toolkit (tested with 12.8 and 13.0),
CMake 3.20 or newer, and Python 3.

```bash
git clone https://github.com/midiareshadi/dandelion.git
cd dandelion
python3 -m pip install -r requirements.txt
scripts/reproduce.sh my_gpu
```

This builds the code, runs the tests, downloads 2.4 GB of data, runs all
benchmarks and prints the tables. It was tested from a fresh clone on an L4
and a T4.

You can also run each step alone:

| Command | What it does |
|---|---|
| `scripts/build.sh` | Builds the code and runs the tests. Works without a GPU |
| `scripts/download_data.sh tg119` | Downloads only the smallest matrix (25 MB) |
| `scripts/run_benchmarks.sh my_gpu tg119` | Runs the benchmark on that matrix |
| `python3 scripts/make_tables.py results/my_gpu.csv` | Prints the tables |

## Use it in your code

The kernel is header-only. Add `include/` to your include path.

```cpp
#include "dandelion/dose_spmv.cuh"

dandelion::CsrMatrix a;                    // fill rows, cols, row_ptr, col, val, scale
dandelion::DoseSpmv spmv(a);               // sorts the rows, copies them to the GPU

dandelion::GpuArray<double> x(weights);    // weights is a std::vector<double>
dandelion::GpuArray<double> y(a.rows);
y.set_zero();                              // once: empty rows are never written
spmv.multiply(x.data(), y.data());         // y = A * x, repeat as often as needed
```

The values in `a` are 16-bit numbers, multiplied by `scale` so that they fit the
16-bit range well. Divide `y` by `a.scale` to get the real dose.
[`scripts/prepare_matrix.py`](scripts/prepare_matrix.py) shows how to choose the scale.

## How it works

Sparse products are usually limited by memory speed. On the L4 and T4, I found
that Liu's kernel is also limited by **64-bit arithmetic**. When I changed only the
arithmetic from 64-bit to 32-bit, and kept the matrix data the same, it ran about
1.4x to 1.5x faster on the L4 and 1.8x faster on the T4. But 32-bit arithmetic is
less accurate, so Dandelion keeps 64-bit results and removes 64-bit *work*:

1. **Smaller indices.** Column numbers take 16 bits instead of 32.
2. **No empty rows.** More than 80% of the rows are empty, so they are not stored.
3. **Integer conversion.** Matrix values go from 16 to 64 bits with integer
   operations, which leaves the FP64 units free. This is exact for all normal numbers.
   If a matrix has other values, Dandelion uses the standard conversion.
4. **Fewer threads for short rows.** Liu's kernel always uses 32 threads per row,
   and must then add 32 partial sums. Dandelion sorts the rows by length and
   gives each row only as many threads as it needs.

Speedup over Liu 2021 after each step:

| | L4 prostate | L4 liver | T4 prostate | T4 liver |
|---|---|---|---|---|
| 1. Smaller indices | 1.17x | 1.16x | 1.03x | 1.03x |
| 2. No empty rows | 1.42x | 1.59x | 1.36x | 1.47x |
| 3. Integer conversion | 1.64x | 1.81x | 1.68x | 1.80x |
| 4. Fewer threads | **2.03x** | **2.30x** | **2.37x** | **2.35x** |

The order matters. Smaller indices alone gain little, because memory is not the only
limit. When most of the 64-bit work is gone, the same change gives 1.43x on the L4
and 1.11x to 1.18x on the T4.

**Is step 4 really about 64-bit work?** Mostly. With 64-bit arithmetic it gives
1.26x to 1.37x. With 32-bit arithmetic it gives only 1.00x to 1.04x on the L4 and
1.17x to 1.20x on the T4.

## What is new, and what is not

Most of these ideas are known: 16-bit values with 64-bit vectors come from
Liu et al., and small indices, sorted rows and integer conversion have all been used
in other sparse or numerical codes. As far as I know, the new part is showing that
64-bit arithmetic limits this dose kernel on real patient matrices, and combining
these ideas to reduce that limit.

## Limits

- **Two patient cases.** Other cases may give other speedups.
- **Sorting takes time.** It takes 0.5 s (prostate) and 1.0 s (liver) on one CPU
  thread, once per matrix. On the L4 it pays off after about 500 products,
  compared with cuSPARSE ALG2.
- **Only `A * x`.** Treatment planning usually also needs the product with the
  transposed matrix, which is not included.
- **At most 65,536 columns** per matrix, because of the 16-bit indices.
- **Liu 2021 is my reimplementation** from the paper. I did not find public code.
- **cuSPARSE uses 32-bit values**, so it reads more data than my kernel.
- **GPUs with strong FP64**, such as the A100, were not tested. I expect a smaller gain there.

## Repository

| Folder | Content |
|---|---|
| [`include/dandelion/`](include/dandelion) | The kernel and the class to use in your code |
| [`benchmark/`](benchmark) | Baselines, diagnostic kernels and the timing program |
| [`tests/`](tests) | Tests for the CPU and the GPU |
| [`scripts/`](scripts) | Build, download, benchmark and tables |
| [`results/`](results) | Full output (`.txt`) and data (`.csv`) for the L4 and T4 |

Before timing, the benchmark runs every version 20 times and compares it with a CPU
result. If one check fails, nothing is timed. The versions then take turns, so
heat and clock changes affect all of them.

## References

- F. Liu, N. Jansson, A. Podobas, A. Fredriksson, S. Markidis,
  *Accelerating Radiation Therapy Dose Calculation with Nvidia GPUs*, 2021. [arXiv:2103.09683][liu]
- D. Craft, M. Bangert, T. Long, D. Papp, J. Unkelbach, *Shared data for intensity
  modulated radiation therapy (IMRT) optimization research: the CORT dataset*,
  GigaScience 3:37, 2014. [Paper][cort], [data](https://doi.org/10.5524/100110)

The patient data is not part of this repository. The scripts download it from GigaDB.

## License

[MIT](LICENSE), by Midia Reshadi.

[liu]: https://arxiv.org/abs/2103.09683
[cort]: https://doi.org/10.1186/2047-217X-3-37
