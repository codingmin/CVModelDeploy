#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/CommonDefine.h"
#include "deploy/ModelDeploy.h"
#include "deploy/ModelDeployImpHelper.h"

namespace {

constexpr int kBatchCount = 32;

const char* GetModelPath() {
  const char* model_path = std::getenv("LLMDEPLOY_ONNX_MODEL");
  if (model_path == nullptr) {
    return nullptr;
  }
  return model_path;
}

std::shared_ptr<deploy::ModelDeploy> GetOrLoadModel() {
  static const std::shared_ptr<deploy::ModelDeploy> model = [] {
    const char* model_path = GetModelPath();
    if (model_path == nullptr) {
      return std::shared_ptr<deploy::ModelDeploy>{};
    }
    auto result = std::make_shared<deploy::ModelDeploy>();
    result->Init(deploy::DeploySettings{});
    result->LoadModel(model_path);
    return result;
  }();
  return model;
}

void ExpectValidPrediction(const std::vector<float>& result, const std::string& tag) {
  ASSERT_FALSE(result.empty()) << tag << ": empty inference output";
  const int max_index =
      static_cast<int>(std::distance(result.begin(), std::ranges::max_element(result)));
  EXPECT_GE(max_index, 0);
  EXPECT_LT(max_index, static_cast<int>(result.size()));
  std::cout << tag << " -> class " << max_index << " (" << imagenet_zh_labels[max_index] << ")"
            << std::endl;
}

void PrintBatchThroughput(const std::string& tag, int frame_count, double ms) {
  std::cout << "[" << tag << "] " << frame_count << " imgs in " << ms << " ms  ("
            << frame_count * 1000.0 / ms << " img/s)" << std::endl;
}

TEST(ModelDeployTensorRTTest, LocalImageRepeatedInference) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  constexpr int kRepeatCount = 5;
  double total_time_ms = 0.0;
  size_t expect_size = 0;
  for (int i = 0; i < kRepeatCount; ++i) {
    const auto start_time = std::chrono::steady_clock::now();
    const std::vector<float> preprocessed_image =
        deploy::ModelDeployImpHelper::PreprocessImage(TEST_ASSET, kTargetH, kTargetW);
    const std::vector<float> result = model_deploy->Inference(preprocessed_image);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time)
            .count();
    total_time_ms += elapsed_ms;
    std::cout << "[Timing] LocalImage #" << i << ": " << elapsed_ms << " ms" << std::endl;

    if (expect_size == 0) {
      expect_size = result.size();
      ExpectValidPrediction(result, "LocalImage");
    } else {
      EXPECT_EQ(result.size(), expect_size);
    }
  }
  EXPECT_GT(expect_size, 0u);
  std::cout << "[Timing] average: " << total_time_ms / kRepeatCount << " ms over " << kRepeatCount
            << " runs" << std::endl;
}

TEST(ModelDeployTensorRTTest, SerialBatch) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  const std::vector<std::string> batch_paths(kBatchCount, TEST_ASSET);

  const auto serial_t0 = std::chrono::steady_clock::now();
  for (const auto& p : batch_paths) {
    const auto blob = deploy::ModelDeployImpHelper::PreprocessImage(p, kTargetH, kTargetW);
    (void)model_deploy->Inference(blob);
  }
  const double serial_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - serial_t0)
          .count();
  EXPECT_GT(serial_ms, 0.0);
  PrintBatchThroughput("Serial", kBatchCount, serial_ms);
}

TEST(ModelDeployTensorRTTest, PipelineBatch) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  const std::vector<std::string> batch_paths(kBatchCount, TEST_ASSET);

  std::atomic<int> ok_frames{0};
  deploy::PipelineOptions opt;
  opt.workers = 8;
  opt.queue_cap = 16;
  opt.on_result = [&ok_frames](const std::vector<float>& result) {
    const int id = ok_frames.fetch_add(1);
    if (id >= 3)
      return;
    const int max_index =
        static_cast<int>(std::distance(result.begin(), std::ranges::max_element(result)));
    std::cout << "[Pipeline] frame #" << id << " -> class " << max_index << " ("
              << imagenet_zh_labels[max_index] << ")" << std::endl;
  };

  const auto pipeline_t0 = std::chrono::steady_clock::now();
  model_deploy->RunBatchInference(batch_paths, opt);
  const double pipeline_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pipeline_t0)
          .count();

  EXPECT_EQ(ok_frames.load(), kBatchCount);
  EXPECT_GT(pipeline_ms, 0.0);

  PrintBatchThroughput("Pipeline", kBatchCount, pipeline_ms);
  std::cout << "[Pipeline] " << ok_frames.load() << "/" << kBatchCount << " ok" << std::endl;
}

TEST(ModelDeployTensorRTTest, InferenceOnLoadGpuSucceeds) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  int current_gpu_id = -1;
  ASSERT_EQ(cudaGetDevice(&current_gpu_id), cudaSuccess);
  EXPECT_GE(current_gpu_id, 0);
  const std::vector<float> blob =
      deploy::ModelDeployImpHelper::PreprocessImage(TEST_ASSET, kTargetH, kTargetW);
  EXPECT_NO_THROW((void)model_deploy->Inference(blob));
}

TEST(ModelDeployTensorRTTest, InferenceOnOtherGpuThrows) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count < 2) {
    GTEST_SKIP() << "needs at least 2 GPUs";
  }
  int load_gpu_id = -1;
  ASSERT_EQ(cudaGetDevice(&load_gpu_id), cudaSuccess);
  const std::vector<float> blob =
      deploy::ModelDeployImpHelper::PreprocessImage(TEST_ASSET, kTargetH, kTargetW);
  ASSERT_EQ(cudaSetDevice((load_gpu_id + 1) % device_count), cudaSuccess);
  EXPECT_THROW((void)model_deploy->Inference(blob), std::runtime_error);
  ASSERT_EQ(cudaSetDevice(load_gpu_id), cudaSuccess);
  EXPECT_NO_THROW((void)model_deploy->Inference(blob));
}

TEST(ModelDeployTensorRTTest, InitRejectsUnknownDeviceThenAcceptsCurrentDevice) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  ASSERT_GT(device_count, 0);

  deploy::ModelDeploy model;
  deploy::DeploySettings settings;
  settings.device_id = device_count;
  EXPECT_THROW(model.Init(settings), std::invalid_argument);
  EXPECT_THROW(model.LoadModel(model_path), std::logic_error);

  int current_device_id = -1;
  ASSERT_EQ(cudaGetDevice(&current_device_id), cudaSuccess);
  settings.device_id = current_device_id;
  EXPECT_NO_THROW(model.Init(settings));
  EXPECT_NO_THROW(model.LoadModel(model_path));
  const std::vector<float> blob =
      deploy::ModelDeployImpHelper::PreprocessImage(TEST_ASSET, kTargetH, kTargetW);
  EXPECT_NO_THROW((void)model.Inference(blob));
}

}
