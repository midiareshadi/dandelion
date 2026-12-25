// Runs the real kernel on a GPU. Without a GPU the test is skipped (code 77).

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

#include "../benchmark/problem.h"
#include "dandelion/dose_spmv.cuh"
#include "random_matrix.h"

namespace {

bool test(bool with_subnormal, int block) {
  const auto a = random_matrix(20000, 5000, 11, with_subnormal);
  const auto x = random_vector(a.cols, 12);
  const auto ref = cpu_multiply(a, x);
  const dandelion::DoseSpmv spmv(a, block);
  const dandelion::GpuArray<double> gx(x);
  dandelion::GpuArray<double> gy(static_cast<size_t>(a.rows));

  std::vector<double> first;
  for (int run = 0; run < 20; ++run) {
    gy.set_zero();
    spmv.multiply(gx.data(), gy.data());
    const auto y = gy.to_host();
    if (run == 0) {
      first = y;
      for (int r = 0; r < a.rows; ++r) {
        double size = 0.0;
        for (int k = a.row_ptr[r]; k < a.row_ptr[r + 1]; ++k)
          size += std::fabs(dandelion::widen<false>(a.val[k])) * x[a.col[k]];
        if (!(std::fabs(y[r] - ref[r]) <= 1e-13 * size)) return false;
      }
    }
    if (std::memcmp(y.data(), first.data(), y.size() * sizeof(double)) != 0) return false;
  }
  return true;
}

}  // namespace

int main() {
  int gpus = 0;
  const cudaError_t error = cudaGetDeviceCount(&gpus);
  if (error != cudaSuccess) {
    std::printf("Test skipped, cannot use a GPU: %s\n", cudaGetErrorString(error));
    return 77;
  }
  try {
    bool ok = true;
    for (bool with_subnormal : {false, true})
      for (int block : {32, 128, 512}) {
        const bool passed = test(with_subnormal, block);
        std::printf("%s  correct and repeatable, block %d, integer conversion %s\n",
                    passed ? "PASS" : "FAIL", block, with_subnormal ? "off" : "on");
        ok &= passed;
      }
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
