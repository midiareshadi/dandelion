// Baseline: the kernel described by F. Liu et al., "Accelerating Radiation
// Therapy Dose Calculation with Nvidia GPUs", 2021, arXiv:2103.09683.
// This is my reimplementation from the paper, not the authors' code.
//
// One warp (32 threads) handles one row. The options add my changes one by one:
//   Packed: list only the non-empty rows
//   Fast:   convert 16-bit values with integer operations
#pragma once

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "dandelion/kernel.cuh"

template <class Index, bool Packed, bool Fast>
__global__ void liu2021_kernel(int rows, const int* __restrict__ row_ptr,
                               const int* __restrict__ row_id, const Index* __restrict__ col,
                               const __half* __restrict__ val, const double* __restrict__ x,
                               double* __restrict__ y) {
  namespace cg = cooperative_groups;
  constexpr int kWarp = dandelion::kWarp;
  auto warp = cg::tiled_partition<kWarp>(cg::this_thread_block());
  const int lane = warp.thread_rank();
  const int i = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
  if (i >= rows) return;
  const int begin = row_ptr[i];
  const int end = row_ptr[i + 1];
  if (begin == end) return;  // y was set to zero before the first run

  const double part = dandelion::lane_sum<kWarp, Fast>(lane, begin, end, col, val, x);
  const double total = cg::reduce(warp, part, cg::plus<double>());
  if (lane == 0) {
    if constexpr (Packed)
      y[row_id[i]] = total;
    else
      y[i] = total;
  }
}
