#include "preprocess/GpuLetterbox.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core/fast_math.hpp>

#include "common/CudaCheck.h"
#include "preprocess/GpuLetterboxKernel.cuh"
#include "preprocess/Letterbox.h"

namespace deploy {

namespace {

constexpr int kCoefScale = 2048;
constexpr size_t kAlign = 16;
constexpr size_t kChunk = size_t{1} << 20;

struct Tables {
  std::vector<int> xofs;
  std::vector<short> xalpha;
  std::vector<int> yofs;
  std::vector<short> ybeta;
};

// Same arithmetic as cv::resize INTER_LINEAR: float source coordinate from the double scale,
// 11-bit weights rounded to nearest even, border columns turned into pure copies.
Tables BuildTables(const cv::Size& src, const cv::Size& dst) {
  const double scale_x = 1.0 / (static_cast<double>(dst.width) / src.width);
  const double scale_y = 1.0 / (static_cast<double>(dst.height) / src.height);
  Tables tables;
  tables.xofs.resize(dst.width);
  tables.xalpha.resize(2 * dst.width);
  tables.yofs.resize(dst.height);
  tables.ybeta.resize(2 * dst.height);
  for (int dx = 0; dx < dst.width; ++dx) {
    float fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
    int sx = cvFloor(fx);
    fx -= sx;
    if (sx < 0) {
      fx = 0;
      sx = 0;
    }
    if (sx + 1 >= src.width) {
      fx = 0;
      sx = src.width - 1;
    }
    tables.xofs[dx] = sx;
    tables.xalpha[2 * dx] = cv::saturate_cast<short>((1.f - fx) * kCoefScale);
    tables.xalpha[2 * dx + 1] = cv::saturate_cast<short>(fx * kCoefScale);
  }
  for (int dy = 0; dy < dst.height; ++dy) {
    float fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
    int sy = cvFloor(fy);
    fy -= sy;
    tables.yofs[dy] = sy;
    tables.ybeta[2 * dy] = cv::saturate_cast<short>((1.f - fy) * kCoefScale);
    tables.ybeta[2 * dy + 1] = cv::saturate_cast<short>(fy * kCoefScale);
  }
  return tables;
}

size_t AlignUp(size_t value, size_t align) {
  return (value + align - 1) / align * align;
}

}

struct GpuLetterbox::Impl {
  explicit Impl(int size) : target(size) {}

  ~Impl() {
    if (host != nullptr) {
      cudaFreeHost(host);
    }
    if (device != nullptr) {
      cudaFree(device);
    }
  }

  void UpdateTables(const cv::Size& size) {
    if (size == source) {
      return;
    }
    source = size;
    scaled = Letterbox::ScaledSize(size, target, info);
    tables = BuildTables(size, scaled);
    image_offset = AlignUp(8 * (scaled.width + scaled.height), kAlign);
  }

  void Reserve(size_t bytes) {
    if (bytes <= capacity) {
      return;
    }
    const size_t new_capacity = AlignUp(bytes, kChunk);
    void* new_host = nullptr;
    void* new_device = nullptr;
    CVMODELDEPLOY_CUDA_CHECK(cudaMallocHost(&new_host, new_capacity));
    try {
      CVMODELDEPLOY_CUDA_CHECK(cudaMalloc(&new_device, new_capacity));
    } catch (...) {
      cudaFreeHost(new_host);
      throw;
    }
    if (host != nullptr) {
      cudaFreeHost(host);
    }
    if (device != nullptr) {
      cudaFree(device);
    }
    host = new_host;
    device = new_device;
    capacity = new_capacity;
  }

  void WriteTables() const {
    auto* out = static_cast<uint8_t*>(host);
    const size_t xofs_bytes = tables.xofs.size() * sizeof(int);
    const size_t yofs_bytes = tables.yofs.size() * sizeof(int);
    std::memcpy(out, tables.xofs.data(), xofs_bytes);
    std::memcpy(out + xofs_bytes, tables.yofs.data(), yofs_bytes);
    std::memcpy(out + xofs_bytes + yofs_bytes, tables.xalpha.data(),
                tables.xalpha.size() * sizeof(short));
    std::memcpy(out + xofs_bytes + yofs_bytes + tables.xalpha.size() * sizeof(short),
                tables.ybeta.data(), tables.ybeta.size() * sizeof(short));
  }

  LetterboxTables DeviceTables() const {
    const auto* base = static_cast<const uint8_t*>(device);
    const size_t xofs_bytes = tables.xofs.size() * sizeof(int);
    const size_t yofs_bytes = tables.yofs.size() * sizeof(int);
    return {reinterpret_cast<const int*>(base),
            reinterpret_cast<const short*>(base + xofs_bytes + yofs_bytes),
            reinterpret_cast<const int*>(base + xofs_bytes),
            reinterpret_cast<const short*>(base + xofs_bytes + yofs_bytes +
                                           tables.xalpha.size() * sizeof(short))};
  }

  const int target;
  cv::Size source{0, 0};
  cv::Size scaled{0, 0};
  LetterboxInfo info;
  Tables tables;
  size_t image_offset = 0;
  void* host = nullptr;
  void* device = nullptr;
  size_t capacity = 0;
};

GpuLetterbox::GpuLetterbox(int target) {
  if (target < 1) {
    throw std::invalid_argument("GpuLetterbox: target must be >= 1, got " + std::to_string(target));
  }
  m_impl = std::make_unique<Impl>(target);
}

GpuLetterbox::~GpuLetterbox() = default;

int GpuLetterbox::target() const {
  return m_impl->target;
}

void GpuLetterbox::Run(const cv::Mat& bgr, const void* dst, cudaStream_t stream) {
  if (bgr.empty()) {
    throw std::invalid_argument("GpuLetterbox::Run: image is empty");
  }
  if (bgr.type() != CV_8UC3) {
    throw std::invalid_argument("GpuLetterbox::Run: expected a CV_8UC3 image, got type " +
                                std::to_string(bgr.type()));
  }
  if (dst == nullptr) {
    throw std::invalid_argument("GpuLetterbox::Run: dst is null");
  }
  if (stream == nullptr) {
    throw std::invalid_argument("GpuLetterbox::Run: stream is null");
  }
  Impl& impl = *m_impl;
  impl.UpdateTables(bgr.size());
  const size_t image_bytes = bgr.step * static_cast<size_t>(bgr.rows);
  const size_t total = impl.image_offset + image_bytes;
  impl.Reserve(total);
  impl.WriteTables();
  std::memcpy(static_cast<uint8_t*>(impl.host) + impl.image_offset, bgr.data, image_bytes);
  CVMODELDEPLOY_CUDA_CHECK(
      cudaMemcpyAsync(impl.device, impl.host, total, cudaMemcpyHostToDevice, stream));
  LaunchLetterboxKernel(static_cast<const uint8_t*>(impl.device) + impl.image_offset, bgr.step,
                        bgr.cols, bgr.rows, impl.scaled.width, impl.scaled.height, impl.info.left,
                        impl.info.top, impl.DeviceTables(),
                        static_cast<float*>(const_cast<void*>(dst)), impl.target, stream);
}

}
