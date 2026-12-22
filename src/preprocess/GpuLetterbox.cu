#include "preprocess/GpuLetterboxKernel.cuh"

#include "common/CudaCheck.h"

namespace deploy {

namespace {

// Mirrors cv::resize INTER_LINEAR on CV_8U: 11-bit fixed-point weights per axis, exact int32
// horizontal pass, then the vertical pass (S >> 4) * beta >> 16 with the +2 >> 2 rounding.
__global__ void LetterboxKernel(const unsigned char* __restrict__ image, int step, int width,
                                int height, int new_width, int new_height, int left, int top,
                                const int* __restrict__ xofs, const short* __restrict__ xalpha,
                                const int* __restrict__ yofs, const short* __restrict__ ybeta,
                                float* __restrict__ dst, int target) {
  const int dx = blockIdx.x * blockDim.x + threadIdx.x;
  const int dy = blockIdx.y * blockDim.y + threadIdx.y;
  if (dx >= target || dy >= target) {
    return;
  }
  const int plane = target * target;
  float* out = dst + static_cast<size_t>(dy) * target + dx;
  const int ux = dx - left;
  const int uy = dy - top;
  if (ux < 0 || uy < 0 || ux >= new_width || uy >= new_height) {
    out[0] = out[plane] = out[2 * plane] = 114.0f / 255.0f;
    return;
  }
  if (new_width == width && new_height == height) {
    const unsigned char* p = image + static_cast<size_t>(uy) * step + 3 * ux;
    out[0] = p[2] / 255.0f;
    out[plane] = p[1] / 255.0f;
    out[2 * plane] = p[0] / 255.0f;
    return;
  }
  const int sx = xofs[ux];
  const int next = 3 * (min(sx + 1, width - 1) - sx);
  const int c0 = xalpha[2 * ux];
  const int c1 = xalpha[2 * ux + 1];
  const int sy = yofs[uy];
  const int b0 = ybeta[2 * uy];
  const int b1 = ybeta[2 * uy + 1];
  const unsigned char* s0 = image + static_cast<size_t>(max(sy, 0)) * step + 3 * sx;
  const unsigned char* s1 = image + static_cast<size_t>(min(sy + 1, height - 1)) * step + 3 * sx;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int h0 = s0[k] * c0 + s0[k + next] * c1;
    const int h1 = s1[k] * c0 + s1[k + next] * c1;
    const int v = (((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16) + 2) >> 2;
    out[(2 - k) * plane] = v / 255.0f;
  }
}

}  // namespace

void LaunchLetterboxKernel(const uint8_t* image, size_t step, int width, int height, int new_width,
                           int new_height, int left, int top, const LetterboxTables& tables,
                           float* dst, int target, cudaStream_t stream) {
  constexpr int kBlock = 16;
  const int blocks = (target + kBlock - 1) / kBlock;
  const dim3 block(kBlock, kBlock);
  const dim3 grid(blocks, blocks);
  LetterboxKernel<<<grid, block, 0, stream>>>(
      image, static_cast<int>(step), width, height, new_width, new_height, left, top, tables.xofs,
      tables.xalpha, tables.yofs, tables.ybeta, dst, target);
  CVMODELDEPLOY_CUDA_CHECK(cudaGetLastError());
}

}
