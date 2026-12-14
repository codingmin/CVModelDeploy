#ifndef CVMODELDEPLOY_CUDA_CHECK_H_
#define CVMODELDEPLOY_CUDA_CHECK_H_

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#define CVMODELDEPLOY_CUDA_CHECK(call)                                                            \
  do {                                                                                        \
    cudaError_t err__ = (call);                                                               \
    if (err__ != cudaSuccess) {                                                               \
      throw std::runtime_error(std::string(#call) + " failed: " + cudaGetErrorString(err__)); \
    }                                                                                         \
  } while (0)

#endif
