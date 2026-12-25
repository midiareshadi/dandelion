// Reads the files written by scripts/prepare_matrix.py, and checks results.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "dandelion/csr_matrix.h"
#include "dandelion/kernel.cuh"

struct Problem {
  dandelion::CsrMatrix a;
  std::vector<double> x;
};

inline Problem load_problem(const std::string& path) {
  constexpr int64_t kMagic = 0x4C495531;  // must match prepare_matrix.py
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(std::fopen(path.c_str(), "rb"),
                                                       &std::fclose);
  if (!file) throw std::runtime_error("cannot open " + path);
  const auto read = [&](auto* out, size_t n) {
    if (std::fread(out, sizeof(*out), n, file.get()) != n)
      throw std::runtime_error(path + " is too short");
  };
  int64_t head[4];
  read(head, 4);
  if (head[0] != kMagic) throw std::runtime_error(path + " was not made by prepare_matrix.py");

  Problem p;
  p.a.rows = static_cast<int>(head[1]);
  p.a.cols = static_cast<int>(head[2]);
  read(&p.a.scale, 1);
  p.a.row_ptr.resize(head[1] + 1);
  p.a.col.resize(head[3]);
  p.a.val.resize(head[3]);
  p.x.resize(head[2]);
  read(p.a.row_ptr.data(), p.a.row_ptr.size());
  read(p.a.col.data(), p.a.col.size());
  read(p.a.val.data(), p.a.val.size());
  read(p.x.data(), p.x.size());
  return p;
}

// A plain CPU product, used as the correct answer.
inline std::vector<double> cpu_multiply(const dandelion::CsrMatrix& a,
                                        const std::vector<double>& x) {
  std::vector<double> y(a.rows, 0.0);
  for (int r = 0; r < a.rows; ++r)
    for (int k = a.row_ptr[r]; k < a.row_ptr[r + 1]; ++k)
      y[r] += dandelion::widen<false>(a.val[k]) * x[a.col[k]];
  return y;
}

// Largest error in any row, relative to that row's own correct value.
inline double max_relative_error(const std::vector<double>& y, const std::vector<double>& ref) {
  double worst = 0.0;
  for (size_t i = 0; i < y.size(); ++i) {
    const double diff = std::fabs(y[i] - ref[i]);
    if (diff == 0.0) continue;
    const double error = ref[i] == 0.0 ? INFINITY : diff / std::fabs(ref[i]);
    if (!(error <= worst)) worst = error;  // written this way to keep NaN
  }
  return worst;
}
