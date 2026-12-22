#ifndef CVMODELDEPLOY_GPU_LETTERBOX_KERNEL_H_
#define CVMODELDEPLOY_GPU_LETTERBOX_KERNEL_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace deploy {

struct LetterboxTables {
  const int* xofs;
  const short* xalpha;
  const int* yofs;
  const short* ybeta;
};

void LaunchLetterboxKernel(const uint8_t* image, size_t step, int width, int height, int new_width,
                           int new_height, int left, int top, const LetterboxTables& tables,
                           float* dst, int target, cudaStream_t stream);

}

#endif
