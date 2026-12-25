// Kernels that explain the results. They are not meant for real use.
#pragma once

#include <algorithm>
#include <chrono>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "dandelion/gpu_array.h"
#include "dandelion/kernel.cuh"

// One warp per non-empty row, with 32-bit arithmetic. It reads the same matrix
// data as the 64-bit version, so a speedup shows the cost of 64-bit arithmetic.
__global__ void packed_fp32_kernel(int rows, const int* __restrict__ row_ptr,
                                          const int* __restrict__ row_id,
                                          const uint16_t* __restrict__ col,
                                          const __half* __restrict__ val,
                                          const float* __restrict__ x, double* __restrict__ y) {
  namespace cg = cooperative_groups;
  constexpr int kWarp = dandelion::kWarp;
  auto warp = cg::tiled_partition<kWarp>(cg::this_thread_block());
  const int i = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
  if (i >= rows) return;
  float part = 0.f;
  for (int k = row_ptr[i] + warp.thread_rank(); k < row_ptr[i + 1]; k += kWarp)
    part += __half2float(val[k]) * x[col[k]];
  const float total = cg::reduce(warp, part, cg::plus<float>());
  if (warp.thread_rank() == 0) y[row_id[i]] = total;
}

// The control: grouped rows with 32-bit arithmetic. If grouping helps less here
// than with 64-bit arithmetic, its gain comes mainly from saving 64-bit work.
template <int Width>
__global__ void grouped_fp32_kernel(int rows, const int* __restrict__ row_ptr,
                                    const int* __restrict__ row_id,
                                    const uint16_t* __restrict__ col,
                                    const __half* __restrict__ val,
                                    const float* __restrict__ x, double* __restrict__ y) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = thread / Width;
  const int lane = thread % Width;
  const bool used = row < rows;
  const int begin = used ? row_ptr[row] : 0;
  const int end = used ? row_ptr[row + 1] : 0;
  float sum = 0.f;
  for (int k = begin + lane; k < end; k += Width) sum += __half2float(val[k]) * x[col[k]];
  for (int step = Width / 2; step > 0; step /= 2)
    sum += __shfl_xor_sync(0xffffffffu, sum, step);
  if (used && lane == 0) y[row_id[row]] = sum;
}

// Reads n values and does almost nothing else.
__global__ void read_kernel(const uint4* p, size_t n, int* out) {
  const size_t threads = size_t{gridDim.x} * blockDim.x;
  unsigned acc = 0;
  for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += threads) {
    const uint4 v = p[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9E3779B9u) *out = 1;  // never true here; keeps the reads alive
}

// Best read bandwidth of the GPU memory, in GB/s.
inline double read_bandwidth_gbs() {
  using Clock = std::chrono::steady_clock;
  dandelion::GpuArray<uint4> data(size_t{1} << 26);  // 1 GiB
  dandelion::GpuArray<int> out(1);
  data.set_zero();
  double best = 0.0;
  for (int i = 0; i < 20; ++i) {
    dandelion::check(cudaDeviceSynchronize(), "synchronize");
    const auto start = Clock::now();
    read_kernel<<<4096, 256>>>(data.data(), data.size(), out.data());
    dandelion::check(cudaDeviceSynchronize(), "bandwidth test");
    const std::chrono::duration<double> seconds = Clock::now() - start;
    best = std::max(best, data.size() * sizeof(uint4) / seconds.count() / 1e9);
  }
  return best;
}
