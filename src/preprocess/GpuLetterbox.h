#ifndef CVMODELDEPLOY_GPU_LETTERBOX_H_
#define CVMODELDEPLOY_GPU_LETTERBOX_H_

#include <cuda_runtime.h>

#include <memory>

#include <opencv2/core.hpp>

#include "common/LetterboxInfo.h"

namespace deploy {

// Letterbox::Resize + Letterbox::ToBlob on the GPU, bit for bit identical to the CPU result,
// written straight into device memory (for example ModelDeploy::DeviceInputView).
class GpuLetterbox {
 public:
  explicit GpuLetterbox(int target);
  ~GpuLetterbox();
  GpuLetterbox(const GpuLetterbox&) = delete;
  GpuLetterbox& operator=(const GpuLetterbox&) = delete;
  GpuLetterbox(GpuLetterbox&&) = delete;
  GpuLetterbox& operator=(GpuLetterbox&&) = delete;

  int target() const;
  // Enqueues on `stream`: upload of the BGR image plus the kernel that produces the
  // 3*target*target f32 CHW blob in `dst` (device memory).
  void Run(const cv::Mat& bgr, const void* dst, cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

}

#endif
