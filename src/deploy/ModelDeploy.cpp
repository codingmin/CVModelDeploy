#include "deploy/ModelDeploy.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "deploy/ModelDeployImpBase.h"
#include "deploy/ModelDeployImpTensorRT.h"

namespace deploy {

ModelDeploy::ModelDeploy() : m_impl(std::make_unique<ModelDeployImpTensorRT>()) {}

ModelDeploy::~ModelDeploy() = default;

void ModelDeploy::LoadModel(const std::string& model_path,
                            const std::vector<std::vector<int64_t>>& input_shapes,
                            const EngineOptions& options, const RuntimeOptions& runtime) {
  m_impl->LoadModel(model_path, input_shapes, options, runtime);
}

std::vector<TensorInfo> ModelDeploy::InputInfos() const {
  return m_impl->InputInfos();
}

std::vector<TensorInfo> ModelDeploy::OutputInfos() const {
  return m_impl->OutputInfos();
}

bool ModelDeploy::LoadedFromCache() const {
  return m_impl->LoadedFromCache();
}

bool ModelDeploy::UsingCudaGraph() const {
  return m_impl->UsingCudaGraph();
}

cudaStream_t ModelDeploy::Stream() const {
  return m_impl->Stream();
}

TensorView ModelDeploy::DeviceInputView(size_t index) const {
  return m_impl->DeviceInputView(index);
}

std::vector<Tensor> ModelDeploy::Inference(std::vector<TensorView> inputs) {
  return m_impl->Inference(std::move(inputs));
}

std::vector<TensorView> ModelDeploy::InferViews(std::vector<TensorView> inputs) {
  return m_impl->InferViews(std::move(inputs));
}

}
