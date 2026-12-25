// The class to use in your own code.
//
//   dandelion::DoseSpmv spmv(matrix);      // sorts the rows, copies to the GPU
//   y.set_zero();                          // once: empty rows are never written
//   spmv.multiply(x.data(), y.data());     // y = A * x, repeat as often as needed
#pragma once

#include "dandelion/csr_matrix.h"
#include "dandelion/gpu_array.h"
#include "dandelion/kernel.cuh"

namespace dandelion {

class DoseSpmv {
 public:
  explicit DoseSpmv(const GroupedMatrix& m, int threads_per_block = 128)
      : groups_(m.groups),
        threads_per_block_(threads_per_block),
        fast_(m.all_normal),
        row_ptr_(m.row_ptr),
        row_id_(m.row_id),
        col_(m.col),
        val_(m.val) {
    if (threads_per_block < kWarp || threads_per_block > 1024 || threads_per_block % kWarp != 0)
      throw std::invalid_argument("threads_per_block must be a multiple of 32, from 32 to 1024");
  }
  explicit DoseSpmv(const CsrMatrix& m, int threads_per_block = 128)
      : DoseSpmv(group_rows(m), threads_per_block) {}

  // x and y are GPU pointers with `cols` and `rows` entries. The call returns
  // before the GPU has finished, like any CUDA kernel launch.
  void multiply(const double* x, double* y, cudaStream_t stream = nullptr) const {
    if (fast_)
      launch_grouped<true>(groups_, threads_per_block_, row_ptr_.data(), row_id_.data(),
                           col_.data(), val_.data(), x, y, stream);
    else
      launch_grouped<false>(groups_, threads_per_block_, row_ptr_.data(), row_id_.data(),
                            col_.data(), val_.data(), x, y, stream);
    check(cudaGetLastError(), "Dandelion kernel launch");
  }

 private:
  std::vector<RowGroup> groups_;
  int threads_per_block_;
  bool fast_;
  GpuArray<int> row_ptr_, row_id_;
  GpuArray<uint16_t> col_;
  GpuArray<__half> val_;
};

}  // namespace dandelion
