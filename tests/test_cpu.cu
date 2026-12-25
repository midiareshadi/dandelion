// Tests that need no GPU. They run the kernel's own row logic on the CPU.

#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

#include "../benchmark/problem.h"
#include "dandelion/csr_matrix.h"
#include "dandelion/kernel.cuh"
#include "random_matrix.h"

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  failures += !ok;
}

// The integer conversion must match the normal one for every normal value.
bool conversion_is_exact() {
  int tested = 0;
  for (int i = 0; i < 65536; ++i) {
    const uint16_t bits = static_cast<uint16_t>(i);
    __half v;
    std::memcpy(&v, &bits, sizeof(v));
    if (!dandelion::is_normal(v)) continue;
    ++tested;
    if (dandelion::widen<true>(v) != dandelion::widen<false>(v)) return false;
  }
  return tested == 2 * 30 * 1024;  // signs x exponents x fractions
}

// Does what the GPU does, one thread at a time.
template <bool Fast>
std::vector<double> emulate(const dandelion::GroupedMatrix& g, const std::vector<double>& x) {
  std::vector<double> y(g.rows, 0.0);
  dandelion::for_each_group(g.groups, 128, [&](auto width, const dandelion::RowGroup& group, int) {
    constexpr int kWidth = decltype(width)::value;
    for (int i = group.first; i < group.first + group.count; ++i)
      for (int lane = 0; lane < kWidth; ++lane)
        y[g.row_id[i]] += dandelion::lane_sum<kWidth, Fast>(
            lane, g.row_ptr[i], g.row_ptr[i + 1], g.col.data(), g.val.data(), x.data());
  });
  return y;
}

// Every non-empty row must appear once, sorted, with enough threads.
bool grouping_is_valid(const dandelion::CsrMatrix& a, const dandelion::GroupedMatrix& g,
                       int steps) {
  std::vector<int> seen(a.rows, 0);
  int next = 0;
  for (const auto& group : g.groups) {
    if (group.first != next) return false;
    for (int i = group.first; i < group.first + group.count; ++i) {
      const int length = g.row_ptr[i + 1] - g.row_ptr[i];
      const int r = g.row_id[i];
      if (length != a.row_ptr[r + 1] - a.row_ptr[r]) return false;
      if (i > 0 && length < g.row_ptr[i] - g.row_ptr[i - 1]) return false;
      if (group.width < dandelion::kWarp && length > group.width * steps) return false;
      ++seen[r];
    }
    next += group.count;
  }
  for (int r = 0; r < a.rows; ++r)
    if (seen[r] != (a.row_ptr[r + 1] > a.row_ptr[r])) return false;
  return next == g.filled_rows();
}

bool rejects_too_many_columns() {
  dandelion::CsrMatrix a;
  a.rows = 0;
  a.cols = 65537;
  a.row_ptr = {0};
  try {
    dandelion::group_rows(a);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  expect(conversion_is_exact(), "integer conversion is exact for every normal 16-bit value");
  expect(rejects_too_many_columns(), "more than 65536 columns are rejected");

  const auto a = random_matrix(3000, 5000, 1);
  const auto x = random_vector(a.cols, 2);
  const auto ref = cpu_multiply(a, x);
  for (int steps : {1, 8, 16, 64}) {
    const auto g = dandelion::group_rows(a, steps);
    char what[80];
    std::snprintf(what, sizeof(what), "rows are grouped correctly, %d steps", steps);
    expect(grouping_is_valid(a, g, steps), what);
    std::snprintf(what, sizeof(what), "product is correct, %d steps", steps);
    // Values have both signs, so compare with the size of the terms, not the sum.
    const auto y = emulate<true>(g, x);
    double worst = 0.0;
    for (int r = 0; r < a.rows; ++r) {
      double size = 0.0;
      for (int k = a.row_ptr[r]; k < a.row_ptr[r + 1]; ++k)
        size += std::fabs(dandelion::widen<false>(a.val[k])) * x[a.col[k]];
      if (size > 0.0) worst = std::max(worst, std::fabs(y[r] - ref[r]) / size);
      else if (y[r] != 0.0) worst = 1.0;
    }
    expect(worst < 1e-13, what);
  }
  expect(dandelion::group_rows(a).all_normal, "normal values allow the integer conversion");
  expect(!dandelion::group_rows(random_matrix(100, 200, 3, true)).all_normal,
         "a subnormal value switches the integer conversion off");

  std::printf("%s\n", failures == 0 ? "All tests passed" : "Some tests failed");
  return failures == 0 ? 0 : 1;
}
