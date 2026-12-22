#ifndef CVMODELDEPLOY_MODEL_DEPLOY_H_
#define CVMODELDEPLOY_MODEL_DEPLOY_H_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "deploy/Tensor.h"

typedef struct CUstream_st* cudaStream_t;

namespace deploy {

enum class Precision { kFP32, kFP16 };

inline std::string ToString(Precision precision) {
  switch (precision) {
    case Precision::kFP32:
      return "fp32";
    case Precision::kFP16:
      return "fp16";
    default:
      return "unknown";
  }
}

struct EngineCacheOptions {
  bool enabled = true;
  std::filesystem::path dir;
};

inline constexpr int kMinBuilderOptimizationLevel = 0;
inline constexpr int kMaxBuilderOptimizationLevel = 5;

struct EngineOptions {
  Precision precision = Precision::kFP32;
  int builder_opt_level = 3;
  EngineCacheOptions engine_cache;
};

struct RuntimeOptions {
  bool cuda_graph = true;
};

class ModelDeployImpBase;

class ModelDeploy {
 public:
  ModelDeploy();
  ~ModelDeploy();

  ModelDeploy(const ModelDeploy&) = delete;
  ModelDeploy& operator=(const ModelDeploy&) = delete;
  ModelDeploy(ModelDeploy&&) = delete;
  ModelDeploy& operator=(ModelDeploy&&) = delete;

  void LoadModel(const std::string& model_path,
                 const std::vector<std::vector<int64_t>>& input_shapes = {},
                 const EngineOptions& options = {}, const RuntimeOptions& runtime = {});
  std::vector<TensorInfo> InputInfos() const;
  std::vector<TensorInfo> OutputInfos() const;
  bool LoadedFromCache() const;
  // True when the inference is replayed as a captured CUDA graph instead of enqueueV3.
  bool UsingCudaGraph() const;
  // Stream the inference is enqueued on; work enqueued on it before an inference call runs ahead of
  // the network.
  cudaStream_t Stream() const;
  // View of input `index` in device memory, valid for the lifetime of the loaded engine. Fill it on
  // Stream() (e.g. with a preprocessing kernel) and pass it back with on_device set: no host copy
  // and no H2D upload happen for that input.
  TensorView DeviceInputView(size_t index) const;
  std::vector<Tensor> Inference(std::vector<TensorView> inputs);
  // Output views alias the model's pinned host buffers and stay valid until the next
  // Inference / InferViews call on this object.
  std::vector<TensorView> InferViews(std::vector<TensorView> inputs);

 private:
  std::unique_ptr<ModelDeployImpBase> m_impl;
};

}

#endif
