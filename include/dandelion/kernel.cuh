// The Dandelion kernel: y = A * x with 16-bit values and 64-bit vectors.
//
// It saves FP64 (64-bit floating point) work, which is scarce on GPUs such as
// the L4 and T4, in two ways:
//   1. Short rows get fewer threads, so fewer partial sums must be added.
//   2. 16-bit values become 64-bit with integer operations.
#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "dandelion/csr_matrix.h"

namespace dandelion {

// Turns a 16-bit value into a 64-bit value.
// Fast = true uses only integer operations. It is exact for normal numbers and
// wrong for all others, so check is_normal() first.
template <bool Fast>
__host__ __device__ inline double widen(__half v) {
  if constexpr (Fast) {
    uint16_t h;
    memcpy(&h, &v, sizeof(h));
    // Move the sign, exponent and fraction, and correct the exponent bias.
    const uint32_t high = (uint32_t{h} & 0x8000u) << 16 |
                          (((uint32_t{h} & 0x7fffu) << 10) + ((1023u - 15u) << 20));
#ifdef __CUDA_ARCH__
    return __hiloint2double(static_cast<int>(high), 0);
#else
    const uint64_t bits = uint64_t{high} << 32;
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
#endif
  } else {
    return static_cast<double>(__half2float(v));
  }
}

// The part of one row that belongs to one of its Width threads.
// It also runs on the CPU, so the tests need no GPU.
template <int Width, bool Fast, class Index>
__host__ __device__ inline double lane_sum(int lane, int begin, int end, const Index* col,
                                           const __half* val, const double* x) {
  double sum = 0.0;
  for (int k = begin + lane; k < end; k += Width) sum += widen<Fast>(val[k]) * x[col[k]];
  return sum;
}

// Width threads share one row, so one warp handles 32 / Width rows.
template <int Width, bool Fast, class Index>
__global__ void grouped_kernel(int rows, const int* __restrict__ row_ptr,
                               const int* __restrict__ row_id, const Index* __restrict__ col,
                               const __half* __restrict__ val, const double* __restrict__ x,
                               double* __restrict__ y) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = thread / Width;
  const int lane = thread % Width;
  const bool used = row < rows;
  const int begin = used ? row_ptr[row] : 0;
  const int end = used ? row_ptr[row + 1] : 0;
  double sum = lane_sum<Width, Fast>(lane, begin, end, col, val, x);
  // No atomics: the order of additions is fixed, so every run gives the same bits.
  for (int step = Width / 2; step > 0; step /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, step);
  if (used && lane == 0) y[row_id[row]] = sum;
}

// Calls f(width as a compile-time constant, group, number of blocks) per group.
template <class F>
void for_each_group(const std::vector<RowGroup>& groups, int threads_per_block, F f) {
  for (const RowGroup& g : groups) {
    const int rows_per_block = threads_per_block / g.width;
    const int blocks = (g.count + rows_per_block - 1) / rows_per_block;
    switch (g.width) {
      case 1: f(std::integral_constant<int, 1>{}, g, blocks); break;
      case 2: f(std::integral_constant<int, 2>{}, g, blocks); break;
      case 4: f(std::integral_constant<int, 4>{}, g, blocks); break;
      case 8: f(std::integral_constant<int, 8>{}, g, blocks); break;
      case 16: f(std::integral_constant<int, 16>{}, g, blocks); break;
      default: f(std::integral_constant<int, 32>{}, g, blocks);
    }
  }
}

// Starts one kernel per group. All pointers are GPU pointers.
template <bool Fast, class Index>
void launch_grouped(const std::vector<RowGroup>& groups, int threads_per_block,
                    const int* row_ptr, const int* row_id, const Index* col, const __half* val,
                    const double* x, double* y, cudaStream_t stream = nullptr) {
  for_each_group(groups, threads_per_block, [&](auto width, const RowGroup& g, int blocks) {
    grouped_kernel<decltype(width)::value, Fast, Index><<<blocks, threads_per_block, 0, stream>>>(
        g.count, row_ptr + g.first, row_id + g.first, col, val, x, y);
  });
}

}  // namespace dandelion
