// Baseline: y = A * x with NVIDIA's cuSPARSE library.
//
// cuSPARSE gets 32-bit values and 32-bit indices. ALG1 is its faster algorithm.
// ALG2 is meant to give identical results on every run.
#pragma once

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include <cusparse.h>

#include "dandelion/gpu_array.h"

inline void check_cusparse(cusparseStatus_t status, const char* what) {
  if (status != CUSPARSE_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuSPARSE ") + what + ": " +
                             cusparseGetErrorString(status));
}

inline std::string cusparse_version() {
  int major = 0, minor = 0, patch = 0;
  check_cusparse(cusparseGetProperty(MAJOR_VERSION, &major), "version");
  check_cusparse(cusparseGetProperty(MINOR_VERSION, &minor), "version");
  check_cusparse(cusparseGetProperty(PATCH_LEVEL, &patch), "version");
  return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

// Returns a function that runs the product. The GPU arrays must outlive it.
// The descriptors are small and live until the program ends.
template <class Vec>
std::function<void()> make_cusparse(int rows, int cols, int64_t nnz, int* row_ptr, int* col,
                                    float* val, Vec* x, Vec* y, cusparseSpMVAlg_t algorithm) {
  static_assert(sizeof(Vec) == 4 || sizeof(Vec) == 8, "Vec must be float or double");
  const cudaDataType type = sizeof(Vec) == 4 ? CUDA_R_32F : CUDA_R_64F;
  static const Vec one = 1, zero = 0;
  const auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;

  cusparseHandle_t handle;
  cusparseSpMatDescr_t a;
  cusparseDnVecDescr_t vx, vy;
  check_cusparse(cusparseCreate(&handle), "start");
  check_cusparse(cusparseCreateCsr(&a, rows, cols, nnz, row_ptr, col, val, CUSPARSE_INDEX_32I,
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F),
                 "matrix");
  check_cusparse(cusparseCreateDnVec(&vx, cols, x, type), "vector x");
  check_cusparse(cusparseCreateDnVec(&vy, rows, y, type), "vector y");
  size_t bytes = 0;
  check_cusparse(cusparseSpMV_bufferSize(handle, op, &one, a, vx, &zero, vy, type, algorithm,
                                         &bytes), "buffer size");
  auto buffer = std::make_shared<dandelion::GpuArray<char>>(bytes);
  if (algorithm == CUSPARSE_SPMV_CSR_ALG1)
    check_cusparse(cusparseSpMV_preprocess(handle, op, &one, a, vx, &zero, vy, type, algorithm,
                                           buffer->data()), "setup");
  return [=] {
    check_cusparse(cusparseSpMV(handle, op, &one, a, vx, &zero, vy, type, algorithm,
                                buffer->data()), "multiply");
  };
}
