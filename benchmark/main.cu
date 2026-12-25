// Compares Dandelion with cuSPARSE and the Liu 2021 kernel on one matrix.
//
//   benchmark MATRIX.bin [--block 128] [--runs 1000] [--csv results.csv]
//
// Every version is checked against a CPU result before it is timed.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "cusparse_baseline.cuh"
#include "dandelion/dose_spmv.cuh"
#include "diagnostics.cuh"
#include "liu2021.cuh"
#include "problem.h"

using dandelion::check;
using dandelion::GpuArray;
using dandelion::GroupedMatrix;
using dandelion::RowGroup;

namespace {

enum class Repeat {
  kReport,     // only report whether results repeat
  kRequire,    // must give the same bits on every run
  kSameAsLiu,  // must also give the same bits as the Liu 2021 kernel
};

struct Version {
  std::string name;
  std::function<void()> run;
  double megabytes;           // least data it must touch
  Repeat repeat = Repeat::kRequire;
  double tolerance = 1e-12;   // largest accepted relative error
  bool float_y = false;       // y holds 32-bit values
  bool compact_y = false;     // y holds only the non-empty rows
  double error = 0.0;
  bool repeatable = true;
  std::vector<double> ms;

  double median() const { return ms[ms.size() / 2]; }
};

struct Options {
  std::string matrix;
  std::string csv;
  int block = 128;
  int runs = 1000;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (++i >= argc) throw std::invalid_argument(arg + " needs a value");
      return argv[i];
    };
    if (arg == "--block") o.block = std::stoi(value());
    else if (arg == "--runs") o.runs = std::stoi(value());
    else if (arg == "--csv") o.csv = value();
    else if (o.matrix.empty() && arg[0] != '-') o.matrix = arg;
    else throw std::invalid_argument("unknown option " + arg);
  }
  if (o.matrix.empty())
    throw std::invalid_argument("usage: benchmark MATRIX.bin [--block N] [--runs N] [--csv FILE]");
  if (o.block < 32 || o.block > 1024 || o.block % 32 != 0)
    throw std::invalid_argument("--block must be a multiple of 32, from 32 to 1024");
  if (o.runs < 1) throw std::invalid_argument("--runs must be at least 1");
  return o;
}

// Runs a version 20 times and checks its accuracy and whether its bits repeat.
bool verify(Version& v, GpuArray<double>& y, const std::vector<double>& ref,
            const std::vector<int>& row_id, std::vector<double>& liu_y) {
  std::vector<double> first;
  for (int run = 0; run < 20; ++run) {
    y.set_zero();
    v.run();
    check(cudaGetLastError(), v.name.c_str());
    std::vector<double> out = y.to_host();
    if (v.float_y) {
      std::vector<float> f(out.size());
      std::memcpy(f.data(), out.data(), f.size() * sizeof(float));
      out.assign(f.begin(), f.end());
    }
    if (v.compact_y) {  // put each result back in its own row
      std::vector<double> full(out.size(), 0.0);
      for (size_t i = 0; i < row_id.size(); ++i) full[row_id[i]] = out[i];
      out.swap(full);
    }
    if (run == 0) {
      v.error = max_relative_error(out, ref);
      first = out;
      if (liu_y.empty() && v.repeat == Repeat::kSameAsLiu) liu_y = out;
    }
    const auto& expected = v.repeat == Repeat::kSameAsLiu ? liu_y : first;
    v.repeatable &= std::memcmp(out.data(), expected.data(), out.size() * sizeof(double)) == 0;
  }
  const bool ok = v.error < v.tolerance && (v.repeatable || v.repeat == Repeat::kReport);
  const char* note = v.repeatable ? "repeatable" : "NOT repeatable";
  if (v.repeat == Repeat::kSameAsLiu)
    note = v.repeatable ? "same bits as liu2021" : "differs from liu2021";
  std::printf("%-26s %-11.2e %s, %s\n", v.name.c_str(), v.error, ok ? "PASS" : "FAIL", note);
  return ok;
}

// The versions take turns, so heating or clock changes affect all of them.
void measure(std::vector<Version>& versions, int runs) {
  constexpr int kRounds = 10, kWarmup = 20;
  const int per_round = (runs + kRounds - 1) / kRounds;
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int round = 0; round < kRounds; ++round)
    for (Version& v : versions)
      for (int i = 0; i < kWarmup + per_round; ++i) {
        check(cudaEventRecord(start), "event");
        v.run();
        check(cudaEventRecord(stop), "event");
        check(cudaEventSynchronize(stop), v.name.c_str());
        float ms = 0.f;
        check(cudaEventElapsedTime(&ms, start, stop), "event");
        if (i >= kWarmup) v.ms.push_back(ms);
      }
  for (Version& v : versions) std::sort(v.ms.begin(), v.ms.end());
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
}

std::string base_name(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  const std::string file = slash == std::string::npos ? path : path.substr(slash + 1);
  return file.substr(0, file.find_last_of('.'));
}

void write_csv(const Options& o, const std::string& gpu, const std::vector<Version>& versions,
               int64_t nnz, double read_gbs) {
  std::FILE* f = std::fopen(o.csv.c_str(), "a");
  if (!f) throw std::runtime_error("cannot write " + o.csv);
  std::fseek(f, 0, SEEK_END);
  if (std::ftell(f) == 0)
    std::fprintf(f, "gpu,matrix,block,version,median_ms,min_ms,gflops,megabytes,"
                    "read_bandwidth_gbs,max_error,repeatable\n");
  for (const Version& v : versions)
    std::fprintf(f, "%s,%s,%d,%s,%.4f,%.4f,%.2f,%.1f,%.1f,%.2e,%s\n", gpu.c_str(),
                 base_name(o.matrix).c_str(), o.block, v.name.c_str(), v.median(), v.ms[0],
                 2.0 * nnz / v.median() / 1e6, v.megabytes, read_gbs, v.error,
                 v.repeatable ? "yes" : "no");
  std::fclose(f);
}

int run(const Options& o) {
  int gpus = 0;
  check(cudaGetDeviceCount(&gpus), "Cannot use a GPU");
  cudaDeviceProp gpu;
  check(cudaGetDeviceProperties(&gpu, 0), "GPU properties");

  const Problem p = load_problem(o.matrix);
  const dandelion::CsrMatrix& a = p.a;
  const int64_t nnz = a.nnz();

  const auto sort_start = std::chrono::steady_clock::now();
  const GroupedMatrix by8 = dandelion::group_rows(a, 8);
  const std::chrono::duration<double, std::milli> sort_ms =
      std::chrono::steady_clock::now() - sort_start;
  const GroupedMatrix by16 = dandelion::group_rows(a, 16);
  const int filled = by8.filled_rows();
  std::printf("Matrix: %d x %d, %lld nonzeros, %d non-empty rows\n", a.rows, a.cols,
              static_cast<long long>(nnz), filled);
  std::printf("GPU: %s, ECC %s\n", gpu.name, gpu.ECCEnabled ? "on" : "off");
  std::printf("Built with CUDA %d.%d.%d, cuSPARSE %s\n", __CUDACC_VER_MAJOR__,
              __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__, cusparse_version().c_str());
  std::printf("Sorting the rows: %.0f ms on one CPU thread, once per matrix\n", sort_ms.count());

  // ---- GPU data ----------------------------------------------------------
  std::vector<int> packed_ptr{0}, row_id;  // non-empty rows in their original order
  for (int r = 0; r < a.rows; ++r)
    if (a.row_ptr[r + 1] > a.row_ptr[r]) {
      row_id.push_back(r);
      packed_ptr.push_back(a.row_ptr[r + 1]);
    }
  const GpuArray<int> g_row_ptr(a.row_ptr), g_packed_ptr(packed_ptr), g_row_id(row_id);
  const GpuArray<int> g_col32(a.col);
  const GpuArray<uint16_t> g_col16(std::vector<uint16_t>(a.col.begin(), a.col.end()));
  const GpuArray<__half> g_val16(a.val);
  std::vector<float> val32(a.val.size());
  std::transform(a.val.begin(), a.val.end(), val32.begin(), [](__half v) { return __half2float(v); });
  const GpuArray<float> g_val32(val32);
  const GpuArray<int> g_sorted_ptr(by8.row_ptr), g_sorted_id(by8.row_id);
  const GpuArray<uint16_t> g_sorted_col16(by8.col);
  const GpuArray<int> g_sorted_col32(std::vector<int>(by8.col.begin(), by8.col.end()));
  const GpuArray<__half> g_sorted_val(by8.val);
  const GpuArray<double> g_x(p.x);
  const GpuArray<float> g_xf(std::vector<float>(p.x.begin(), p.x.end()));
  GpuArray<double> g_y(static_cast<size_t>(a.rows));  // shared by all versions

  const double* x = g_x.data();
  const float* xf = g_xf.data();
  double* y = g_y.data();
  float* yf = reinterpret_cast<float*>(y);
  const int block = o.block;

  // Least data each version must touch, in MB.
  const double vectors = (8.0 * a.cols + 8.0 * filled) / 1e6;
  const double all_rows = 4.0 * (a.rows + 1.0) / 1e6;
  const double packed_rows = (4.0 * (filled + 1.0) + 4.0 * filled) / 1e6;
  const double data32 = 6.0 * nnz / 1e6, data16 = 4.0 * nnz / 1e6;

  std::vector<Version> versions;

  // ---- cuSPARSE ----------------------------------------------------------
  const auto cusparse_mb = [&](double rows, int bytes) {
    return (8.0 * nnz + 4.0 * (rows + 1.0) + bytes * (a.cols + rows)) / 1e6;
  };
  for (const bool compact : {false, true}) {
    const std::string prefix = compact ? "cusparse-compact" : "cusparse";
    const int rows = compact ? filled : a.rows;
    int* ptr = compact ? g_packed_ptr.data() : g_row_ptr.data();
    for (const auto algorithm : {CUSPARSE_SPMV_CSR_ALG1, CUSPARSE_SPMV_CSR_ALG2})
      versions.push_back({prefix + (algorithm == CUSPARSE_SPMV_CSR_ALG1 ? "-alg1" : "-alg2"),
                          make_cusparse<double>(rows, a.cols, nnz, ptr, g_col32.data(),
                                                g_val32.data(), g_x.data(), y, algorithm),
                          cusparse_mb(rows, 8), Repeat::kReport, 1e-12, false, compact});
    versions.push_back({prefix + "-alg1-fp32",
                        make_cusparse<float>(rows, a.cols, nnz, ptr, g_col32.data(),
                                             g_val32.data(), g_xf.data(), yf,
                                             CUSPARSE_SPMV_CSR_ALG1),
                        cusparse_mb(rows, 4), Repeat::kReport, 1e-4, true, compact});
  }

  // ---- Liu 2021, then one change at a time -------------------------------
  const int per_block = block / dandelion::kWarp;
  const int all_blocks = (a.rows + per_block - 1) / per_block;
  const int packed_blocks = (filled + per_block - 1) / per_block;
  versions.push_back({"liu2021", [&] {
    liu2021_kernel<int, false, false><<<all_blocks, block>>>(
        a.rows, g_row_ptr.data(), nullptr, g_col32.data(), g_val16.data(), x, y);
  }, data32 + all_rows + vectors, Repeat::kSameAsLiu});
  versions.push_back({"liu2021-idx16", [&] {
    liu2021_kernel<uint16_t, false, false><<<all_blocks, block>>>(
        a.rows, g_row_ptr.data(), nullptr, g_col16.data(), g_val16.data(), x, y);
  }, data16 + all_rows + vectors, Repeat::kSameAsLiu});
  versions.push_back({"packed-idx32", [&] {
    liu2021_kernel<int, true, false><<<packed_blocks, block>>>(
        filled, g_packed_ptr.data(), g_row_id.data(), g_col32.data(), g_val16.data(), x, y);
  }, data32 + packed_rows + vectors, Repeat::kSameAsLiu});
  versions.push_back({"packed-idx16", [&] {
    liu2021_kernel<uint16_t, true, false><<<packed_blocks, block>>>(
        filled, g_packed_ptr.data(), g_row_id.data(), g_col16.data(), g_val16.data(), x, y);
  }, data16 + packed_rows + vectors, Repeat::kSameAsLiu});
  if (by8.all_normal)
    versions.push_back({"packed-idx16-int", [&] {
      liu2021_kernel<uint16_t, true, true><<<packed_blocks, block>>>(
          filled, g_packed_ptr.data(), g_row_id.data(), g_col16.data(), g_val16.data(), x, y);
    }, data16 + packed_rows + vectors, Repeat::kSameAsLiu});

  // ---- Dandelion ---------------------------------------------------------
  const dandelion::DoseSpmv spmv(by8, block);
  const double dandelion_mb = data16 + packed_rows + vectors;
  versions.push_back({"dandelion-no-int", [&] {
    dandelion::launch_grouped<false>(by8.groups, block, g_sorted_ptr.data(), g_sorted_id.data(),
                                     g_sorted_col16.data(), g_sorted_val.data(), x, y);
  }, dandelion_mb});
  versions.push_back({"dandelion", [&] { spmv.multiply(x, y); }, dandelion_mb});
  if (by8.all_normal) {
    versions.push_back({"dandelion-16-steps", [&] {
      dandelion::launch_grouped<true>(by16.groups, block, g_sorted_ptr.data(), g_sorted_id.data(),
                                      g_sorted_col16.data(), g_sorted_val.data(), x, y);
    }, dandelion_mb});
    versions.push_back({"dandelion-idx32", [&] {
      dandelion::launch_grouped<true>(by8.groups, block, g_sorted_ptr.data(), g_sorted_id.data(),
                                      g_sorted_col32.data(), g_sorted_val.data(), x, y);
    }, data32 + packed_rows + vectors});
  }

  // ---- diagnostics: 32-bit arithmetic, not accurate enough for real use --
  versions.push_back({"diagnostic-packed-fp32", [&] {
    packed_fp32_kernel<<<packed_blocks, block>>>(filled, g_packed_ptr.data(), g_row_id.data(),
                                                 g_col16.data(), g_val16.data(), xf, y);
  }, dandelion_mb, Repeat::kRequire, 1e-4});
  versions.push_back({"diagnostic-grouped-fp32", [&] {
    dandelion::for_each_group(by8.groups, block, [&](auto width, const RowGroup& g, int blocks) {
      grouped_fp32_kernel<decltype(width)::value><<<blocks, block>>>(
          g.count, g_sorted_ptr.data() + g.first, g_sorted_id.data() + g.first,
          g_sorted_col16.data(), g_sorted_val.data(), xf, y);
    });
  }, dandelion_mb, Repeat::kRequire, 1e-4});

  // ---- check, then measure -----------------------------------------------
  const std::vector<double> ref = cpu_multiply(a, p.x);
  std::vector<double> liu_y;
  bool ok = true;
  std::printf("\n%-26s %-11s %s\n", "Version", "Max error", "Result");
  for (Version& v : versions) ok &= verify(v, g_y, ref, row_id, liu_y);
  if (!ok) {
    std::fprintf(stderr, "A check failed, so nothing was timed.\n");
    return 1;
  }

  measure(versions, o.runs);
  const double read_gbs = read_bandwidth_gbs();
  const auto liu = std::find_if(versions.begin(), versions.end(),
                                [](const Version& v) { return v.name == "liu2021"; });
  std::printf("\nThreads per block: %d, timed runs: %zu, read bandwidth: %.1f GB/s\n", block,
              liu->ms.size(), read_gbs);
  std::printf("%-26s %10s %10s %8s %8s %7s %8s\n", "Version", "median ms", "min ms", "GFLOPS",
              "MB", "% read", "vs liu");
  for (const Version& v : versions)
    std::printf("%-26s %10.4f %10.4f %8.1f %8.1f %6.0f%% %7.2fx\n", v.name.c_str(), v.median(),
                v.ms[0], 2.0 * nnz / v.median() / 1e6, v.megabytes,
                100.0 * v.megabytes / v.median() / read_gbs, liu->median() / v.median());
  if (!o.csv.empty()) write_csv(o, gpu.name, versions, nnz, read_gbs);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(parse(argc, argv));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
  }
}
