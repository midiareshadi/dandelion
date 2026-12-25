// A small random matrix with empty, short and very long rows.
#pragma once

#include <random>
#include <vector>

#include "dandelion/csr_matrix.h"

inline dandelion::CsrMatrix random_matrix(int rows, int cols, unsigned seed,
                                          bool with_subnormal = false) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> value(-1000.f, 1000.f);
  dandelion::CsrMatrix a;
  a.rows = rows;
  a.cols = cols;
  a.row_ptr.push_back(0);
  for (int r = 0; r < rows; ++r) {
    int length = 0;
    if (rng() % 3 != 0) length = 1 << (rng() % 11);          // 1 to 1024
    if (length > 1) length += static_cast<int>(rng() % length);
    if (length > cols) length = cols;
    const int start = static_cast<int>(rng() % (cols - length + 1));
    for (int k = 0; k < length; ++k) {
      float v = value(rng);
      if (v > -1.f && v < 1.f) v = 1.f;                      // stay a normal number
      a.col.push_back(start + k);
      a.val.push_back(__float2half(v));
    }
    a.row_ptr.push_back(static_cast<int>(a.col.size()));
  }
  if (with_subnormal && !a.val.empty()) a.val[0] = __float2half(1e-6f);
  return a;
}

inline std::vector<double> random_vector(int size, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> value(0.0, 1.0);
  std::vector<double> x(size);
  for (double& v : x) v = value(rng);
  return x;
}
