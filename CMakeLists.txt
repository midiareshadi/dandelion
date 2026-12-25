cmake_minimum_required(VERSION 3.20)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
# Turing (T4) and Ada (L4). One program contains the code for both.
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 89 CACHE STRING "GPU architectures" FORCE)
endif()

project(dandelion LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(dandelion INTERFACE)
target_include_directories(dandelion INTERFACE include)

add_executable(benchmark benchmark/main.cu)
target_link_libraries(benchmark PRIVATE dandelion CUDA::cusparse)

enable_testing()
foreach(name test_cpu test_gpu)
  add_executable(${name} tests/${name}.cu)
  target_link_libraries(${name} PRIVATE dandelion)
  add_test(NAME ${name} COMMAND ${name})
endforeach()
set_tests_properties(test_gpu PROPERTIES SKIP_RETURN_CODE 77)
