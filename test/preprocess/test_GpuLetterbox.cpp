#include "preprocess/GpuLetterbox.h"

#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "preprocess/Letterbox.h"

namespace {

const char* const kSkipMessage = "needs a CUDA device";

void CheckCuda(cudaError_t code) {
  if (code != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(code));
  }
}

void RequireCuda() {
  int count = 0;
  CheckCuda(cudaGetDeviceCount(&count));
  if (count == 0) {
    GTEST_SKIP() << kSkipMessage;
  }
}

class CudaStream {
 public:
  CudaStream() { CheckCuda(cudaStreamCreate(&m_stream)); }
  ~CudaStream() { cudaStreamDestroy(m_stream); }
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;
  cudaStream_t get() const { return m_stream; }

 private:
  cudaStream_t m_stream = nullptr;
};

class DeviceBuffer {
 public:
  explicit DeviceBuffer(size_t bytes) : m_bytes(bytes) { CheckCuda(cudaMalloc(&m_device, bytes)); }
  ~DeviceBuffer() { cudaFree(m_device); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void* get() const { return m_device; }
  void Fill(unsigned char value) { CheckCuda(cudaMemset(m_device, value, m_bytes)); }
  std::vector<float> Download() const {
    std::vector<float> host(m_bytes / sizeof(float));
    CheckCuda(cudaMemcpy(host.data(), m_device, m_bytes, cudaMemcpyDeviceToHost));
    return host;
  }

 private:
  size_t m_bytes;
  void* m_device = nullptr;
};

cv::Mat RandomImage(int rows, int cols, uint64_t seed) {
  cv::Mat image(rows, cols, CV_8UC3);
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> dist(0, 255);
  for (int y = 0; y < rows; ++y) {
    uint8_t* row = image.ptr<uint8_t>(y);
    for (int x = 0; x < cols * 3; ++x) {
      row[x] = static_cast<uint8_t>(dist(rng));
    }
  }
  return image;
}

std::vector<float> CpuBlob(const cv::Mat& bgr, int target, deploy::LetterboxInfo* info) {
  return deploy::Letterbox::ToBlob(deploy::Letterbox::Resize(bgr, target, *info));
}

std::vector<float> GpuBlob(deploy::GpuLetterbox& gpu, const cv::Mat& bgr,
                           const CudaStream& stream) {
  const int target = gpu.target();
  DeviceBuffer buffer(3 * static_cast<size_t>(target) * target * sizeof(float));
  buffer.Fill(0xFF);
  gpu.Run(bgr, buffer.get(), stream.get());
  CheckCuda(cudaStreamSynchronize(stream.get()));
  return buffer.Download();
}

void ExpectBitwise(const std::vector<float>& actual, const std::vector<float>& expect,
                   const std::string& tag) {
  ASSERT_EQ(actual.size(), expect.size()) << tag;
  for (size_t i = 0; i < expect.size(); ++i) {
    ASSERT_EQ(std::memcmp(&actual[i], &expect[i], sizeof(float)), 0)
        << tag << ": first difference at float " << i;
  }
}

TEST(GpuLetterboxTest, TargetAndInvalidArguments) {
  deploy::GpuLetterbox gpu(640);
  EXPECT_EQ(gpu.target(), 640);
  EXPECT_THROW((deploy::GpuLetterbox(0)), std::invalid_argument);
  EXPECT_THROW((deploy::GpuLetterbox(-7)), std::invalid_argument);

  RequireCuda();
  CudaStream stream;
  const cv::Mat bgr = RandomImage(32, 48, 1);
  DeviceBuffer buffer(3 * 640 * 640 * sizeof(float));
  EXPECT_THROW(gpu.Run(cv::Mat(), buffer.get(), stream.get()), std::invalid_argument);
  EXPECT_THROW(gpu.Run(bgr, nullptr, stream.get()), std::invalid_argument);
  EXPECT_THROW(gpu.Run(bgr, buffer.get(), nullptr), std::invalid_argument);
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  EXPECT_THROW(gpu.Run(gray, buffer.get(), stream.get()), std::invalid_argument);
  cv::Mat float_image;
  bgr.convertTo(float_image, CV_32FC3);
  EXPECT_THROW(gpu.Run(float_image, buffer.get(), stream.get()), std::invalid_argument);
}

template <class Action>
bool Throws(Action&& action) {
  try {
    action();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

TEST(GpuLetterboxTest, MatchesTheCpuLetterboxBitForBit) {
  RequireCuda();
  CudaStream stream;
  const std::vector<cv::Size> sizes = {
      {810, 1080},  {640, 640},   {100, 100}, {1280, 720}, {127, 63},  {1, 1},
      {1, 300},     {300, 1},     {641, 639}, {639, 641},  {2, 2},     {811, 1080},
      {1920, 1080}, {1080, 1920}, {640, 641}, {641, 640},  {319, 200}, {1023, 1024}};
  uint64_t seed = 100;
  for (int target : {640, 320, 4}) {
    deploy::GpuLetterbox gpu(target);
    for (const cv::Size& size : sizes) {
      const cv::Mat bgr = RandomImage(size.height, size.width, seed++);
      const std::string tag = std::to_string(size.width) + "x" + std::to_string(size.height) +
                              " -> " + std::to_string(target);
      deploy::LetterboxInfo info;
      std::vector<float> expect;
      const bool cpu_throws = Throws([&] { expect = CpuBlob(bgr, target, &info); });
      std::vector<float> actual;
      const bool gpu_throws = Throws([&] { actual = GpuBlob(gpu, bgr, stream); });
      EXPECT_EQ(gpu_throws, cpu_throws) << tag;
      if (!cpu_throws) {
        ExpectBitwise(actual, expect, tag);
      }
    }
  }
}

TEST(GpuLetterboxTest, MatchesTheBusImageAndPaddedStep) {
  RequireCuda();
  CudaStream stream;
  deploy::GpuLetterbox gpu(640);
  const cv::Mat bgr = cv::imread(YOLO_TEST_ASSET, cv::IMREAD_COLOR);
  ASSERT_FALSE(bgr.empty());
  deploy::LetterboxInfo info;
  ExpectBitwise(GpuBlob(gpu, bgr, stream), CpuBlob(bgr, 640, &info), "bus.jpg");

  const size_t row_bytes = static_cast<size_t>(bgr.cols) * 3u;
  const size_t padded_step = row_bytes + 16u;
  std::vector<uint8_t> padded(static_cast<size_t>(bgr.rows) * padded_step, 0);
  for (int r = 0; r < bgr.rows; ++r) {
    std::memcpy(padded.data() + static_cast<size_t>(r) * padded_step, bgr.ptr(r), row_bytes);
  }
  const cv::Mat padded_image(bgr.rows, bgr.cols, CV_8UC3, padded.data(), padded_step);
  ExpectBitwise(GpuBlob(gpu, padded_image, stream), CpuBlob(padded_image, 640, &info),
                "padded step");
}

TEST(GpuLetterboxTest, GrowsItsBuffersAndNeverReusesStalePixels) {
  RequireCuda();
  CudaStream stream;
  deploy::GpuLetterbox gpu(640);
  deploy::LetterboxInfo info;
  const std::vector<cv::Mat> images = {RandomImage(64, 64, 11), RandomImage(2160, 3840, 12),
                                       RandomImage(64, 64, 13), RandomImage(64, 64, 11)};
  std::vector<float> first;
  for (size_t i = 0; i < images.size(); ++i) {
    const std::vector<float> expect = CpuBlob(images[i], 640, &info);
    const std::vector<float> actual = GpuBlob(gpu, images[i], stream);
    ExpectBitwise(actual, expect, "round " + std::to_string(i));
    if (i == 0) {
      first = actual;
    } else if (i == 1) {
      EXPECT_NE(std::memcmp(actual.data(), first.data(), first.size() * sizeof(float)), 0);
    } else if (i == 3) {
      EXPECT_EQ(std::memcmp(actual.data(), first.data(), first.size() * sizeof(float)), 0)
          << "pixels of the larger image must not survive";
    }
  }
}

}
