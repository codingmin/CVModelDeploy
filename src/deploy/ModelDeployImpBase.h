#ifndef CVMODELDEPLOY_MODEL_DEPLOY_IMP_BASE_H_
#define CVMODELDEPLOY_MODEL_DEPLOY_IMP_BASE_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "deploy/ModelDeploy.h"
#include "deploy/Tensor.h"

namespace deploy {

class ModelDeployImpBase {
 public:
  ModelDeployImpBase() = default;
  virtual ~ModelDeployImpBase() = default;

  ModelDeployImpBase(const ModelDeployImpBase&) = delete;
  ModelDeployImpBase& operator=(const ModelDeployImpBase&) = delete;
  ModelDeployImpBase(ModelDeployImpBase&&) = delete;
  ModelDeployImpBase& operator=(ModelDeployImpBase&&) = delete;

  virtual void LoadModel(const std::string& model_path,
                         const std::vector<std::vector<int64_t>>& input_shapes,
                         const EngineOptions& options, const RuntimeOptions& runtime) = 0;
  virtual std::vector<TensorInfo> InputInfos() const = 0;
  virtual std::vector<TensorInfo> OutputInfos() const = 0;
  virtual bool LoadedFromCache() const = 0;
  virtual bool UsingCudaGraph() const = 0;
  virtual cudaStream_t Stream() const = 0;
  virtual TensorView DeviceInputView(size_t index) const = 0;

  virtual std::vector<Tensor> Inference(std::vector<TensorView> inputs) = 0;
  virtual std::vector<TensorView> InferViews(std::vector<TensorView> inputs) = 0;
};

}

#endif
