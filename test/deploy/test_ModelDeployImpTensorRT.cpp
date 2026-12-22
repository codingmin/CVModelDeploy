#include "deploy/ModelDeploy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <unistd.h>

#include "common/ImagenetLabels.h"
#include "core/InferPipeline.hpp"
#include "preprocess/ImagePreprocess.h"

namespace {

constexpr int kBatchCount = 32;
constexpr int kWorkers = 8;
constexpr size_t kQueueCap = 16;
constexpr int kTargetH = 224;
constexpr int kTargetW = 224;
constexpr float kFp16LogitTolerance = 0.25f;
constexpr float kRebuildLogitTolerance = 0.02f;
const std::vector<std::vector<int64_t>> kInputShapes = {{1, 3, kTargetH, kTargetW}};
const char* const kSkipMessage =
    "set CVMODELDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";

struct Frame {
  std::string path;
  std::vector<float> blob;
};

const char* GetModelPath() {
  const char* model_path = std::getenv("CVMODELDEPLOY_ONNX_MODEL");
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
    result->LoadModel(model_path, kInputShapes);
    return result;
  }();
  return model;
}

deploy::TensorInfo ImageInput(const deploy::ModelDeploy& model) {
  return model.InputInfos().front();
}

std::vector<float> LoadImageBlob(const deploy::ModelDeploy& model) {
  const deploy::TensorInfo input = ImageInput(model);
  return deploy::ImagePreprocess::PreprocessImage(TEST_ASSET, static_cast<int>(input.shape[2]),
                                                  static_cast<int>(input.shape[3]));
}

std::vector<float> InferFloat(deploy::ModelDeploy& model, const std::vector<float>& blob,
                              const std::vector<int64_t>& shape) {
  std::vector<deploy::Tensor> outputs = model.Inference({deploy::MakeTensorView(blob, shape)});
  return deploy::FromTensor<float>(outputs.front());
}

std::span<const float> InferFloatView(deploy::ModelDeploy& model, const std::vector<float>& blob,
                                      const std::vector<int64_t>& shape) {
  const std::vector<deploy::TensorView> views =
      model.InferViews({deploy::MakeTensorView(blob, shape)});
  const deploy::TensorView& view = views.front();
  return {static_cast<const float*>(view.data), deploy::NumElements(view.shape)};
}

int Top1Index(const std::vector<float>& logits) {
  return static_cast<int>(std::distance(logits.begin(), std::ranges::max_element(logits)));
}

void ExpectValidPrediction(const std::vector<float>& result, const std::string& tag) {
  ASSERT_FALSE(result.empty()) << tag << ": empty inference output";
  const int max_index = Top1Index(result);
  ASSERT_GE(max_index, 0);
  ASSERT_LT(max_index, static_cast<int>(kImagenetLabels.size()));
  std::cout << tag << " -> class " << max_index << " (" << kImagenetLabels[max_index] << ")"
            << std::endl;
}

void ExpectNear(const std::vector<float>& actual, const std::vector<float>& expect,
                float tolerance = 1e-5f) {
  ASSERT_EQ(actual.size(), expect.size());
  for (size_t i = 0; i < expect.size(); ++i) {
    EXPECT_NEAR(actual[i], expect[i], tolerance) << "index " << i;
  }
}

template <class Action>
std::string CatchRuntimeError(Action&& action) {
  try {
    action();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

template <class Action>
std::string CatchInvalidArgument(Action&& action) {
  try {
    action();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return {};
}

void PrintBatchThroughput(const std::string& tag, int frame_count, double ms) {
  std::cout << "[" << tag << "] " << frame_count << " imgs in " << ms << " ms  ("
            << frame_count * 1000.0 / ms << " img/s)" << std::endl;
}

TEST(ModelDeployImpTensorRTTest, LocalImageRepeatedInference) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  constexpr int kRepeatCount = 5;
  const deploy::TensorInfo input = ImageInput(*model);
  double total_time_ms = 0.0;
  size_t expect_size = 0;
  for (int i = 0; i < kRepeatCount; ++i) {
    const auto start_time = std::chrono::steady_clock::now();
    const std::vector<float> blob = LoadImageBlob(*model);
    const std::vector<float> result = InferFloat(*model, blob, input.shape);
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

TEST(ModelDeployImpTensorRTTest, SerialBatch) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const std::vector<std::string> batch_paths(kBatchCount, TEST_ASSET);
  const deploy::TensorInfo input = ImageInput(*model);
  const int target_h = static_cast<int>(input.shape[2]);
  const int target_w = static_cast<int>(input.shape[3]);

  const auto serial_t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kBatchCount; ++i) {
    const auto blob = deploy::ImagePreprocess::PreprocessImage(batch_paths[i], target_h, target_w);
    (void)InferFloat(*model, blob, input.shape);
  }
  const double serial_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - serial_t0)
          .count();
  EXPECT_GT(serial_ms, 0.0);
  PrintBatchThroughput("Serial", kBatchCount, serial_ms);
}

TEST(ModelDeployImpTensorRTTest, PipelineBatch) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const deploy::TensorInfo input = ImageInput(*model);
  const int target_h = static_cast<int>(input.shape[2]);
  const int target_w = static_cast<int>(input.shape[3]);
  const std::vector<std::string> batch_paths(kBatchCount, TEST_ASSET);
  std::atomic<int> ok_frames{0};

  const auto pipeline_t0 = std::chrono::steady_clock::now();
  deploy::InferPipeline<std::string, Frame> pipeline;
  pipeline.SetPipe(kQueueCap);
  pipeline.SetProducer(
      kWorkers, [target_h, target_w](const std::string& path) -> std::optional<Frame> {
        try {
          return Frame{path, deploy::ImagePreprocess::PreprocessImage(path, target_h, target_w)};
        } catch (const std::exception&) {
          std::cout << "warn: decode failed, skip frame: " << path << std::endl;
          return std::nullopt;
        }
      });
  pipeline.SetConsumer([&model, &ok_frames, &input](Frame frame) {
    const std::vector<float> result = InferFloat(*model, frame.blob, input.shape);
    const int id = ok_frames.fetch_add(1);
    if (id >= 3) {
      return;
    }
    const int max_index = Top1Index(result);
    std::cout << "[Pipeline] frame #" << id << " -> class " << max_index << " ("
              << kImagenetLabels[max_index] << ")" << std::endl;
  });
  pipeline.Start();
  for (const std::string& path : batch_paths) {
    pipeline.Submit(path);
  }
  pipeline.WaitStop();
  const double pipeline_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pipeline_t0)
          .count();

  EXPECT_EQ(ok_frames.load(), kBatchCount);
  EXPECT_GT(pipeline_ms, 0.0);
  PrintBatchThroughput("Pipeline", kBatchCount, pipeline_ms);
  std::cout << "[Pipeline] " << ok_frames.load() << "/" << kBatchCount << " ok" << std::endl;
}

const std::filesystem::path& TestCacheDir() {
  static const std::filesystem::path dir = [] {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("cvmodeldeploy_engine_cache_gpu_" + std::to_string(getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    return dir;
  }();
  return dir;
}

std::vector<std::string> EngineFileNames(const std::filesystem::path& dir) {
  std::vector<std::string> names;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (entry.path().extension() == ".engine") {
      names.push_back(entry.path().filename().string());
    }
  }
  return names;
}

deploy::EngineOptions CacheIn(const std::filesystem::path& dir) {
  deploy::EngineOptions options;
  options.engine_cache.dir = dir;
  return options;
}

deploy::EngineOptions Fp16In(const std::filesystem::path& dir) {
  deploy::EngineOptions options = CacheIn(dir);
  options.precision = deploy::Precision::kFP16;
  return options;
}

deploy::EngineOptions DisabledIn(const std::filesystem::path& dir) {
  deploy::EngineOptions options = CacheIn(dir);
  options.engine_cache.enabled = false;
  return options;
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const std::string& value) : m_name(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      m_old = old;
      m_set = true;
    }
    Set(value.c_str());
  }
  ~ScopedEnv() { Set(m_set ? m_old.c_str() : nullptr); }

 private:
  void Set(const char* value) {
    if (value == nullptr) {
      unsetenv(m_name.c_str());
    } else {
      setenv(m_name.c_str(), value, 1);
    }
  }
  std::string m_name;
  std::string m_old;
  bool m_set = false;
};

class ReadOnlyDir {
 public:
  explicit ReadOnlyDir(const std::filesystem::path& path) : m_path(path) {
    std::filesystem::permissions(path, std::filesystem::perms::owner_all);
    std::filesystem::permissions(
        path,
        std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec |
            std::filesystem::perms::group_read | std::filesystem::perms::group_exec |
            std::filesystem::perms::others_read | std::filesystem::perms::others_exec,
        std::filesystem::perm_options::replace);
  }
  ~ReadOnlyDir() {
    std::error_code error;
    std::filesystem::permissions(m_path, std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::replace, error);
    std::filesystem::remove_all(m_path, error);
  }

 private:
  std::filesystem::path m_path;
};

TEST(ModelDeployImpTensorRTTest, EngineCacheStoresThenReloadsAndRebuildsACorruptFile) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::filesystem::path dir = TestCacheDir();
  ASSERT_TRUE(EngineFileNames(dir).empty());
  deploy::ModelDeploy built;
  built.LoadModel(model_path, kInputShapes, CacheIn(dir));
  EXPECT_FALSE(built.LoadedFromCache());
  ASSERT_EQ(EngineFileNames(dir).size(), 1u);
  const std::vector<float> logits =
      InferFloat(built, LoadImageBlob(built), ImageInput(built).shape);
  ExpectValidPrediction(logits, "built");

  deploy::ModelDeploy cached;
  cached.LoadModel(model_path, kInputShapes, CacheIn(dir));
  EXPECT_TRUE(cached.LoadedFromCache());
  EXPECT_EQ(EngineFileNames(dir).size(), 1u);
  ExpectNear(InferFloat(cached, LoadImageBlob(cached), ImageInput(cached).shape), logits, 1e-6f);

  const std::filesystem::path engine = dir / EngineFileNames(dir).front();
  std::vector<char> head(64);
  {
    std::ifstream in(engine, std::ios::binary);
    in.read(head.data(), static_cast<std::streamsize>(head.size()));
  }
  {
    std::ofstream out(engine, std::ios::binary | std::ios::trunc);
    out.write(head.data(), static_cast<std::streamsize>(head.size()));
  }
  deploy::ModelDeploy repaired;
  repaired.LoadModel(model_path, kInputShapes, CacheIn(dir));
  EXPECT_FALSE(repaired.LoadedFromCache());
  EXPECT_GT(std::filesystem::file_size(engine), 1u << 20);
  const std::vector<float> rebuilt =
      InferFloat(repaired, LoadImageBlob(repaired), ImageInput(repaired).shape);
  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < logits.size(); ++i) {
    max_abs_diff = std::max(max_abs_diff, std::abs(rebuilt[i] - logits[i]));
  }
  std::cout << "rebuild vs first build logits: max abs diff " << max_abs_diff << std::endl;
  EXPECT_EQ(Top1Index(rebuilt), Top1Index(logits));
  EXPECT_LT(max_abs_diff, kRebuildLogitTolerance);
  deploy::ModelDeploy again;
  again.LoadModel(model_path, kInputShapes, CacheIn(dir));
  EXPECT_TRUE(again.LoadedFromCache());
}

TEST(ModelDeployImpTensorRTTest, EngineCacheKeepsPrecisionsApartAndCanBeDisabled) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::filesystem::path dir = TestCacheDir();
  deploy::ModelDeploy fp32_model;
  fp32_model.LoadModel(model_path, kInputShapes, CacheIn(dir));
  const size_t before = EngineFileNames(dir).size();
  deploy::ModelDeploy fp16_model;
  fp16_model.LoadModel(model_path, kInputShapes, Fp16In(dir));
  EXPECT_FALSE(fp16_model.LoadedFromCache());
  const std::vector<std::string> names = EngineFileNames(dir);
  ASSERT_EQ(names.size(), before + 1);
  size_t fp16_files = 0;
  for (const std::string& name : names) {
    fp16_files += name.find(".fp16.") != std::string::npos ? 1u : 0u;
    EXPECT_NE(name.find(".sm"), std::string::npos);
  }
  EXPECT_EQ(fp16_files, 1u);
  EXPECT_EQ(ImageInput(fp16_model).dtype, deploy::DType::kF32);

  deploy::ModelDeploy disabled;
  disabled.LoadModel(model_path, kInputShapes, DisabledIn(dir));
  EXPECT_FALSE(disabled.LoadedFromCache());
  EXPECT_EQ(EngineFileNames(dir).size(), names.size());
}

TEST(ModelDeployImpTensorRTTest, EngineCacheFallsBackToTheUserCacheDirWhenTheModelDirIsReadOnly) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::filesystem::path dir = TestCacheDir();
  deploy::ModelDeploy warm;
  warm.LoadModel(model_path, kInputShapes, CacheIn(dir));
  const std::filesystem::path model_dir = dir / "models";
  std::filesystem::create_directories(model_dir);
  const std::filesystem::path copy = model_dir / "model.onnx";
  std::filesystem::copy_file(model_path, copy, std::filesystem::copy_options::overwrite_existing);
  const ReadOnlyDir read_only(model_dir);
  ScopedEnv cache_dir("CVMODELDEPLOY_CACHE_DIR", dir.string());
  const size_t before = EngineFileNames(dir).size();

  deploy::ModelDeploy model;
  model.LoadModel(copy, kInputShapes);
  EXPECT_TRUE(model.LoadedFromCache());
  EXPECT_FALSE(std::filesystem::exists(model_dir / ".cvmodeldeploy"));
  EXPECT_EQ(EngineFileNames(dir).size(), before);
  ExpectValidPrediction(InferFloat(model, LoadImageBlob(model), ImageInput(model).shape),
                        "fallback");
}

TEST(ModelDeployImpTensorRTTest, CudaGraphReplaysNewInputsAndMatchesEagerOutputs) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::filesystem::path dir = TestCacheDir();
  deploy::ModelDeploy graph_model;
  graph_model.LoadModel(model_path, kInputShapes, CacheIn(dir));
  EXPECT_TRUE(graph_model.UsingCudaGraph());
  deploy::RuntimeOptions eager_runtime;
  eager_runtime.cuda_graph = false;
  deploy::ModelDeploy eager_model;
  eager_model.LoadModel(model_path, kInputShapes, CacheIn(dir), eager_runtime);
  EXPECT_FALSE(eager_model.UsingCudaGraph());
  EXPECT_TRUE(eager_model.LoadedFromCache());

  const std::vector<float> blob = LoadImageBlob(graph_model);
  const std::vector<int64_t>& shape = ImageInput(graph_model).shape;
  const std::vector<float> zeros(blob.size(), 0.0f);
  const std::vector<float> graph_image = InferFloat(graph_model, blob, shape);
  const std::vector<float> eager_image = InferFloat(eager_model, blob, shape);
  EXPECT_EQ(graph_image, eager_image);
  const std::vector<float> graph_zeros = InferFloat(graph_model, zeros, shape);
  EXPECT_EQ(graph_zeros, InferFloat(eager_model, zeros, shape));
  EXPECT_NE(graph_zeros, graph_image);
  EXPECT_EQ(InferFloat(graph_model, zeros, shape), graph_zeros);
  EXPECT_EQ(InferFloat(graph_model, blob, shape), graph_image);
  ExpectValidPrediction(graph_image, "cuda graph");
  const std::span<const float> view = InferFloatView(graph_model, blob, shape);
  EXPECT_TRUE(std::equal(view.begin(), view.end(), graph_image.begin()));
  EXPECT_THROW((void)graph_model.InferViews({}), std::runtime_error);
}

TEST(ModelDeployImpTensorRTTest, DeviceInputViewSkipsTheHostCopyAndMatchesHostInputs) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::filesystem::path dir = TestCacheDir();
  deploy::RuntimeOptions eager_runtime;
  eager_runtime.cuda_graph = false;
  deploy::ModelDeploy graph_model;
  graph_model.LoadModel(model_path, kInputShapes, CacheIn(dir));
  deploy::ModelDeploy eager_model;
  eager_model.LoadModel(model_path, kInputShapes, CacheIn(dir), eager_runtime);
  EXPECT_TRUE(graph_model.UsingCudaGraph());
  EXPECT_FALSE(eager_model.UsingCudaGraph());
  ASSERT_NE(graph_model.Stream(), nullptr);
  ASSERT_NE(eager_model.Stream(), nullptr);

  const deploy::TensorInfo input = ImageInput(graph_model);
  const deploy::TensorView view = graph_model.DeviceInputView(0);
  EXPECT_EQ(view.dtype, input.dtype);
  EXPECT_EQ(view.shape, input.shape);
  EXPECT_TRUE(view.on_device);
  ASSERT_NE(view.data, nullptr);
  EXPECT_EQ(graph_model.DeviceInputView(0).data, view.data);
  EXPECT_THROW((void)graph_model.DeviceInputView(1), std::out_of_range);
  EXPECT_THROW((void)graph_model.DeviceInputView(1), std::logic_error);

  const std::vector<float> blob = LoadImageBlob(graph_model);
  const std::vector<float> zeros(blob.size(), 0.0f);
  const size_t bytes = blob.size() * sizeof(float);
  const std::vector<float> expect = InferFloat(graph_model, blob, input.shape);
  const std::vector<float> expect_zeros = InferFloat(graph_model, zeros, input.shape);
  ASSERT_NE(expect, expect_zeros);
  ExpectValidPrediction(expect, "host input");

  const auto run_device = [&](deploy::ModelDeploy& model, const deploy::TensorView& device_view) {
    const std::vector<deploy::TensorView> views = model.InferViews({device_view});
    return std::vector<float>(static_cast<const float*>(views.front().data),
                              static_cast<const float*>(views.front().data) + expect.size());
  };
  for (deploy::ModelDeploy* model : {&graph_model, &eager_model}) {
    ASSERT_EQ(cudaMemcpy(const_cast<void*>(view.data), blob.data(), bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(run_device(*model, view), expect) << (model->UsingCudaGraph() ? "graph" : "eager");

    void* other = nullptr;
    ASSERT_EQ(cudaMalloc(&other, bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(other, zeros.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    const deploy::TensorView other_view{input.dtype, input.shape, other, true};
    EXPECT_EQ(run_device(*model, other_view), expect_zeros);
    const deploy::TensorView wrong_shape{input.dtype, {1, 3, 224, 225}, other, true};
    const std::string shape_message =
        CatchRuntimeError([&] { (void)model->InferViews({wrong_shape}); });
    EXPECT_NE(shape_message.find("shape mismatch"), std::string::npos);
    ASSERT_EQ(cudaFree(other), cudaSuccess);
  }
}

TEST(ModelDeployImpTensorRTTest, BuilderOptimizationLevelGetsItsOwnCacheFile) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::filesystem::path dir = TestCacheDir();
  const size_t before = EngineFileNames(dir).size();
  deploy::EngineOptions options = CacheIn(dir);
  options.builder_opt_level = 0;
  deploy::ModelDeploy model;
  model.LoadModel(model_path, kInputShapes, options);
  EXPECT_FALSE(model.LoadedFromCache());
  const std::vector<std::string> names = EngineFileNames(dir);
  ASSERT_EQ(names.size(), before + 1);
  size_t opt0_files = 0;
  for (const std::string& name : names) {
    opt0_files += name.find(".opt0.") != std::string::npos ? 1u : 0u;
  }
  EXPECT_EQ(opt0_files, 1u);
  ExpectValidPrediction(InferFloat(model, LoadImageBlob(model), ImageInput(model).shape), "opt0");

  deploy::ModelDeploy cached;
  cached.LoadModel(model_path, kInputShapes, options);
  EXPECT_TRUE(cached.LoadedFromCache());
  deploy::ModelDeploy rejected;
  const std::string message = CatchInvalidArgument([&] {
    deploy::EngineOptions bad = CacheIn(dir);
    bad.builder_opt_level = deploy::kMaxBuilderOptimizationLevel + 1;
    rejected.LoadModel(model_path, kInputShapes, bad);
  });
  EXPECT_EQ(message, "ModelDeployImpTensorRT::LoadModel: unsupported builder optimization level 6");
  EXPECT_EQ(EngineFileNames(dir).size(), names.size());
}

TEST(ModelDeployImpTensorRTTest, InferenceOnLoadGpuSucceeds) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  int current_gpu_id = -1;
  ASSERT_EQ(cudaGetDevice(&current_gpu_id), cudaSuccess);
  EXPECT_GE(current_gpu_id, 0);
  EXPECT_NO_THROW((void)InferFloat(*model, LoadImageBlob(*model), ImageInput(*model).shape));
}

TEST(ModelDeployImpTensorRTTest, InferenceOnOtherGpuThrows) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count < 2) {
    GTEST_SKIP() << "needs at least 2 GPUs";
  }
  int load_gpu_id = -1;
  ASSERT_EQ(cudaGetDevice(&load_gpu_id), cudaSuccess);
  const std::vector<float> blob = LoadImageBlob(*model);
  const std::vector<int64_t> shape = ImageInput(*model).shape;
  ASSERT_EQ(cudaSetDevice((load_gpu_id + 1) % device_count), cudaSuccess);
  EXPECT_THROW((void)InferFloat(*model, blob, shape), std::runtime_error);
  ASSERT_EQ(cudaSetDevice(load_gpu_id), cudaSuccess);
  EXPECT_NO_THROW((void)InferFloat(*model, blob, shape));
}

TEST(ModelDeployImpTensorRTTest, LoadModelRejectsBadCallsThenGoodPathSucceeds) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }

  deploy::ModelDeploy model;
  EXPECT_THROW(model.LoadModel("/nonexistent/no_such_model.onnx"), std::runtime_error);
  const std::string message = CatchRuntimeError([&] { model.LoadModel(model_path); });
  EXPECT_NE(message.find("needs input_shapes"), std::string::npos);

  ASSERT_NO_THROW(model.LoadModel(model_path, kInputShapes));
  EXPECT_NO_THROW(model.LoadModel("/nonexistent/other.onnx"));
  const deploy::TensorInfo input = ImageInput(model);
  const std::vector<float> logits = InferFloat(model, LoadImageBlob(model), input.shape);
  ExpectValidPrediction(logits, "LoadModel");
  ExpectNear(InferFloat(model, LoadImageBlob(model), input.shape), logits);
}

TEST(ModelDeployImpTensorRTTest, LoadModelRejectsWrongShapeSpec) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }

  deploy::ModelDeploy model;
  const std::vector<std::vector<int64_t>> kWrongSpecs[] = {
      {{1, 3, kTargetH}},
      {{1, 3, kTargetH, kTargetW}, {1, 3, kTargetH, kTargetW}},
      {{1, 0, kTargetH, kTargetW}},
  };
  for (const auto& spec : kWrongSpecs) {
    EXPECT_THROW(model.LoadModel(model_path, spec), std::runtime_error);
  }
}

TEST(ModelDeployImpTensorRTTest, LoadModelRejectsUnsupportedPrecisionEvenWhenLoaded) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  deploy::ModelDeploy model;
  EXPECT_THROW(
      (void)model.LoadModel(model_path, kInputShapes,
                            deploy::EngineOptions{static_cast<deploy::Precision>(3), 3, {}}),
      std::invalid_argument);
  ASSERT_NO_THROW(model.LoadModel(model_path, kInputShapes));
  EXPECT_THROW(
      (void)model.LoadModel(model_path, kInputShapes,
                            deploy::EngineOptions{static_cast<deploy::Precision>(-1), 3, {}}),
      std::invalid_argument);
}

TEST(ModelDeployImpTensorRTTest, LoadModelFp16KeepsFloatIoAndStaysCloseToFp32) {
  const char* model_path = GetModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipMessage;
  }
  deploy::ModelDeploy fp32_model;
  fp32_model.LoadModel(model_path, kInputShapes);
  deploy::ModelDeploy fp16_model;
  fp16_model.LoadModel(model_path, kInputShapes,
                       deploy::EngineOptions{deploy::Precision::kFP16, 3, {}});
  for (const deploy::ModelDeploy* model : {&fp32_model, &fp16_model}) {
    EXPECT_EQ(model->InputInfos().front().dtype, deploy::DType::kF32);
    EXPECT_EQ(model->OutputInfos().front().dtype, deploy::DType::kF32);
    EXPECT_EQ(model->InputInfos().front().shape, kInputShapes.front());
  }

  const std::vector<float> blob = LoadImageBlob(fp32_model);
  const std::vector<int64_t> shape = ImageInput(fp32_model).shape;
  const std::vector<float> logits32 = InferFloat(fp32_model, blob, shape);
  const std::vector<float> logits16 = InferFloat(fp16_model, blob, shape);
  ExpectValidPrediction(logits16, "fp16");
  ASSERT_EQ(logits32.size(), logits16.size());
  EXPECT_EQ(Top1Index(logits16), Top1Index(logits32));
  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < logits32.size(); ++i) {
    max_abs_diff = std::max(max_abs_diff, std::abs(logits32[i] - logits16[i]));
  }
  std::cout << "fp16 vs fp32 logits: max abs diff " << max_abs_diff << std::endl;
  EXPECT_LT(max_abs_diff, kFp16LogitTolerance);
  ExpectNear(InferFloat(fp16_model, blob, shape), logits16);
}

TEST(ModelDeployImpTensorRTTest, InferViewsAliasesThePinnedOutputUntilTheNextCall) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }
  const deploy::TensorInfo input = ImageInput(*model);
  const deploy::TensorInfo output = model->OutputInfos().front();
  const std::vector<float> blob = LoadImageBlob(*model);

  const std::vector<deploy::TensorView> views =
      model->InferViews({deploy::MakeTensorView(blob, input.shape)});
  ASSERT_EQ(views.size(), 1u);
  EXPECT_EQ(views[0].dtype, output.dtype);
  EXPECT_EQ(views[0].shape, output.shape);
  ASSERT_NE(views[0].data, nullptr);
  const auto* view_data = static_cast<const float*>(views[0].data);
  const std::vector<float> from_view(view_data, view_data + deploy::NumElements(output.shape));
  ExpectNear(from_view, InferFloat(*model, blob, input.shape), 1e-6f);
  ExpectValidPrediction(from_view, "InferViews");

  const std::vector<float> zeros(blob.size(), 0.0f);
  const std::vector<deploy::TensorView> again =
      model->InferViews({deploy::MakeTensorView(zeros, input.shape)});
  ASSERT_EQ(again.size(), 1u);
  EXPECT_EQ(again[0].data, views[0].data);
  const std::vector<float> from_zeros(static_cast<const float*>(again[0].data),
                                      static_cast<const float*>(again[0].data) + 1000);
  ExpectNear(from_zeros, InferFloat(*model, zeros, input.shape), 1e-6f);
  EXPECT_NE(from_zeros, from_view);
  ExpectNear(std::vector<float>(view_data, view_data + 1000), from_zeros, 1e-6f);

  const std::vector<float> owned = InferFloat(*model, blob, input.shape);
  ExpectNear(std::vector<float>(view_data, view_data + 1000), owned, 1e-6f);
}

TEST(ModelDeployImpTensorRTTest, InferViewsRejectsBadInputsLikeInference) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::vector<float> blob = LoadImageBlob(*model);
  const deploy::TensorInfo input = ImageInput(*model);
  std::string message =
      CatchRuntimeError([&] { (void)model->InferViews(std::vector<deploy::TensorView>{}); });
  EXPECT_NE(message.find("InferViews: input count mismatch"), std::string::npos);
  const deploy::TensorView null_view{deploy::DType::kF32, input.shape, nullptr};
  message = CatchRuntimeError(
      [&] { (void)model->InferViews(std::vector<deploy::TensorView>{null_view}); });
  EXPECT_NE(message.find("InferViews: input \"" + input.name + "\" has null data"),
            std::string::npos);
  const deploy::TensorView wrong_shape{
      deploy::DType::kF32, {1, 3 * kTargetH * kTargetW}, blob.data()};
  message = CatchRuntimeError(
      [&] { (void)model->InferViews(std::vector<deploy::TensorView>{wrong_shape}); });
  EXPECT_NE(message.find("InferViews: input \"" + input.name + "\" shape mismatch"),
            std::string::npos);
  const deploy::TensorView wrong_dtype{deploy::DType::kF16, input.shape, blob.data()};
  message = CatchRuntimeError(
      [&] { (void)model->InferViews(std::vector<deploy::TensorView>{wrong_dtype}); });
  EXPECT_NE(message.find("InferViews: input \"" + input.name + "\" dtype mismatch"),
            std::string::npos);
  EXPECT_NO_THROW((void)InferFloatView(*model, blob, input.shape));
}

TEST(ModelDeployImpTensorRTTest, InputInfosMatchEngineInput) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const std::vector<deploy::TensorInfo> infos = model->InputInfos();
  ASSERT_EQ(infos.size(), 1u);
  EXPECT_FALSE(infos[0].name.empty());
  EXPECT_EQ(infos[0].dtype, deploy::DType::kF32);
  EXPECT_EQ(infos[0].shape, (std::vector<int64_t>{1, 3, kTargetH, kTargetW}));
}

TEST(ModelDeployImpTensorRTTest, OutputInfosMatchEngineOutput) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const std::vector<deploy::TensorInfo> infos = model->OutputInfos();
  ASSERT_EQ(infos.size(), 1u);
  EXPECT_FALSE(infos[0].name.empty());
  EXPECT_EQ(infos[0].dtype, deploy::DType::kF32);
  EXPECT_EQ(infos[0].shape, (std::vector<int64_t>{1, 1000}));
}

TEST(ModelDeployImpTensorRTTest, InferenceReturnsOutputTensor) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const deploy::TensorInfo input = ImageInput(*model);
  const deploy::TensorInfo output = model->OutputInfos().front();
  const std::vector<deploy::Tensor> outputs =
      model->Inference({deploy::MakeTensorView(LoadImageBlob(*model), input.shape)});
  ASSERT_EQ(outputs.size(), 1u);
  EXPECT_EQ(outputs[0].dtype, output.dtype);
  EXPECT_EQ(outputs[0].shape, output.shape);
  EXPECT_EQ(outputs[0].data.size(), 1000u * sizeof(float));
  ExpectValidPrediction(deploy::FromTensor<float>(outputs[0]), "InferenceReturnsOutputTensor");
}

TEST(ModelDeployImpTensorRTTest, WrongInputCountThrows) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  EXPECT_THROW((void)model->Inference(std::vector<deploy::TensorView>{}), std::runtime_error);
  const std::vector<deploy::TensorInfo> infos = model->InputInfos();
  ASSERT_EQ(infos.size(), 1u);
  std::vector<deploy::TensorView> too_many{
      deploy::MakeTensorView(LoadImageBlob(*model), infos[0].shape),
      deploy::MakeTensorView(LoadImageBlob(*model), infos[0].shape)};
  EXPECT_THROW((void)model->Inference(std::move(too_many)), std::runtime_error);
}

TEST(ModelDeployImpTensorRTTest, WrongShapeThrows) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const std::vector<float> blob = LoadImageBlob(*model);
  const deploy::TensorInfo input = ImageInput(*model);
  const deploy::TensorView wrong{deploy::DType::kF32,
                                 {1, static_cast<int64_t>(deploy::NumElements(input.shape))},
                                 blob.data()};
  EXPECT_THROW((void)model->Inference(std::vector<deploy::TensorView>{wrong}), std::runtime_error);
}

TEST(ModelDeployImpTensorRTTest, WrongDtypeThrows) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const std::vector<float> blob = LoadImageBlob(*model);
  const deploy::TensorView wrong{deploy::DType::kF16, ImageInput(*model).shape, blob.data()};
  EXPECT_THROW((void)model->Inference(std::vector<deploy::TensorView>{wrong}), std::runtime_error);
}

TEST(ModelDeployImpTensorRTTest, NullDataThrows) {
  auto model = GetOrLoadModel();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }

  const deploy::TensorView wrong{deploy::DType::kF32, ImageInput(*model).shape, nullptr};
  EXPECT_THROW((void)model->Inference(std::vector<deploy::TensorView>{wrong}), std::runtime_error);
}

}
