// A small owner for GPU memory, and error checks for CUDA calls.
#pragma once

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace dandelion {

inline void check(cudaError_t error, const char* what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

template <class T>
class GpuArray {
 public:
  GpuArray() = default;
  explicit GpuArray(size_t size) : size_(size) {
    if (size > 0) check(cudaMalloc(&data_, size * sizeof(T)), "GPU memory allocation");
  }
  explicit GpuArray(const std::vector<T>& host) : GpuArray(host.size()) {
    if (size_ > 0)
      check(cudaMemcpy(data_, host.data(), size_ * sizeof(T), cudaMemcpyHostToDevice),
            "copy to GPU");
  }
  ~GpuArray() { cudaFree(data_); }
  GpuArray(GpuArray&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
  GpuArray& operator=(GpuArray&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    return *this;
  }
  GpuArray(const GpuArray&) = delete;
  GpuArray& operator=(const GpuArray&) = delete;

  T* data() const { return data_; }
  size_t size() const { return size_; }

  void set_zero() { check(cudaMemset(data_, 0, size_ * sizeof(T)), "clear GPU memory"); }

  std::vector<T> to_host() const {
    std::vector<T> host(size_);
    if (size_ > 0)
      check(cudaMemcpy(host.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost),
            "copy from GPU");
    return host;
  }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

}  // namespace dandelion
