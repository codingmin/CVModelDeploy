#ifndef CVMODELDEPLOY_MODEL_DEPLOY_IMP_TENSOR_RT_H_
#define CVMODELDEPLOY_MODEL_DEPLOY_IMP_TENSOR_RT_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/Logger.h"
#include "deploy/ModelDeployImpBase.h"

namespace deploy {

class ModelDeployImpTensorRT : public ModelDeployImpBase {
 public:
  ModelDeployImpTensorRT() = default;

  ~ModelDeployImpTensorRT() override;

  ModelDeployImpTensorRT(const ModelDeployImpTensorRT&) = delete;
  ModelDeployImpTensorRT& operator=(const ModelDeployImpTensorRT&) = delete;
  ModelDeployImpTensorRT(ModelDeployImpTensorRT&&) = delete;
  ModelDeployImpTensorRT& operator=(ModelDeployImpTensorRT&&) = delete;

  void LoadModel(const std::string& model_path,
                 const std::vector<std::vector<int64_t>>& input_shapes,
                 const EngineOptions& options, const RuntimeOptions& runtime) override;
  std::vector<TensorInfo> InputInfos() const override;
  std::vector<TensorInfo> OutputInfos() const override;
  bool LoadedFromCache() const override { return m_loaded_from_cache; }
  bool UsingCudaGraph() const override { return m_graph_exec != nullptr; }
  cudaStream_t Stream() const override;
  TensorView DeviceInputView(size_t index) const override;
  std::vector<Tensor> Inference(std::vector<TensorView> inputs) override;
  std::vector<TensorView> InferViews(std::vector<TensorView> inputs) override;

 private:
  struct Binding {
    TensorInfo info;
    size_t count = 0;
    void* device = nullptr;
    std::byte* host = nullptr;
  };

  void CreateRuntime();
  void SetEngine(std::shared_ptr<nvinfer1::ICudaEngine> engine, const std::string& context);
  bool SetEngineFromBytes(const std::vector<std::byte>& bytes, const std::string& context);
  void InitInferenceResources(nvinfer1::ICudaEngine& engine);
  static void ReleaseBindings(std::vector<Binding>& bindings);
  void RequireLoaded(const std::string& context) const;
  void Enqueue(std::vector<TensorView>& inputs, const std::string& context);
  void SubmitInference();
  bool CaptureCudaGraph();
  void Warmup();

  std::shared_ptr<nvinfer1::ILogger> m_logger = std::make_shared<MyLogger>();
  std::unique_ptr<nvinfer1::IRuntime> m_runtime;
  std::shared_ptr<nvinfer1::ICudaEngine> m_engine;
  std::unique_ptr<nvinfer1::IExecutionContext> m_context;
  int m_device_id = -1;
  cudaStream_t m_stream = nullptr;
  cudaGraphExec_t m_graph_exec = nullptr;
  std::vector<Binding> m_inputs;
  std::vector<Binding> m_outputs;
  bool m_loaded_from_cache = false;
};

}

#endif
