// Host-side matrix types and the row grouping used by the Dandelion kernel.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#include <cuda_fp16.h>

namespace dandelion {

constexpr int kWarp = 32;  // threads that run together on an NVIDIA GPU

// A sparse matrix in CSR (Compressed Sparse Row) format with 16-bit values.
// The stored values are the real values multiplied by `scale`, a power of two.
// Divide the result of a product by `scale` to get real units.
struct CsrMatrix {
  int rows = 0;
  int cols = 0;
  double scale = 1.0;
  std::vector<int> row_ptr;  // rows + 1 entries
  std::vector<int> col;
  std::vector<__half> val;

  int64_t nnz() const { return static_cast<int64_t>(val.size()); }
};

// A run of rows that all use `width` threads each.
struct RowGroup {
  int width;
  int first;
  int count;
};

// The same matrix prepared for the kernel: empty rows are removed, the other
// rows are sorted by length, and column indices take 16 bits.
struct GroupedMatrix {
  int rows = 0;  // rows of the original matrix
  int cols = 0;
  std::vector<int> row_ptr;
  std::vector<int> row_id;  // original number of each stored row
  std::vector<uint16_t> col;
  std::vector<__half> val;
  std::vector<RowGroup> groups;
  bool all_normal = true;  // true if the fast integer conversion is exact

  int filled_rows() const { return static_cast<int>(row_id.size()); }
};

// True unless the value is zero, subnormal, infinity or NaN.
inline bool is_normal(__half v) {
  uint16_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  const int exponent = (bits >> 10) & 31;
  return exponent > 0 && exponent < 31;
}

// Fewest threads (a power of two, at most 32) that finish a row in `steps`.
inline int threads_for(int length, int steps) {
  int width = 1;
  while (width < kWarp && length > width * steps) width *= 2;
  return width;
}

inline GroupedMatrix group_rows(const CsrMatrix& a, int steps = 8) {
  if (a.cols > 65536)
    throw std::invalid_argument("16-bit column indices allow at most 65536 columns");
  if (steps < 1) throw std::invalid_argument("steps must be at least 1");
  if (a.row_ptr.size() != static_cast<size_t>(a.rows) + 1 || a.col.size() != a.val.size())
    throw std::invalid_argument("inconsistent CSR arrays");

  GroupedMatrix g;
  g.rows = a.rows;
  g.cols = a.cols;
  g.all_normal = std::all_of(a.val.begin(), a.val.end(), is_normal);

  const auto length = [&](int r) { return a.row_ptr[r + 1] - a.row_ptr[r]; };
  for (int r = 0; r < a.rows; ++r)
    if (length(r) > 0) g.row_id.push_back(r);
  std::stable_sort(g.row_id.begin(), g.row_id.end(),
                   [&](int r, int s) { return length(r) < length(s); });

  g.row_ptr.reserve(g.row_id.size() + 1);
  g.col.reserve(a.col.size());
  g.val.reserve(a.val.size());
  g.row_ptr.push_back(0);
  for (int r : g.row_id) {
    for (int k = a.row_ptr[r]; k < a.row_ptr[r + 1]; ++k) {
      g.col.push_back(static_cast<uint16_t>(a.col[k]));
      g.val.push_back(a.val[k]);
    }
    g.row_ptr.push_back(static_cast<int>(g.col.size()));

    const int width = threads_for(length(r), steps);
    if (g.groups.empty() || g.groups.back().width != width)
      g.groups.push_back({width, static_cast<int>(g.row_ptr.size()) - 2, 0});
    ++g.groups.back().count;
  }
  return g;
}

}  // namespace dandelion
