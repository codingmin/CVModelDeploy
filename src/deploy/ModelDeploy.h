#ifndef LLMDEPLOY_MODEL_DEPLOY_H_
#define LLMDEPLOY_MODEL_DEPLOY_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace deploy {

enum class Platform { kGpu, kCpu };

enum class Framework { kTensorRT };

struct DeploySettings {
  Platform platform = Platform::kGpu;
  Framework framework = Framework::kTensorRT;
  int device_id = 0;
};

struct PipelineOptions {
  int workers = 8;
  size_t queue_cap = 16;
  std::function<void(const std::vector<float>&)> on_result;
};

class ModelDeployImpBase;

class ModelDeploy {
 public:
  ModelDeploy();
  explicit ModelDeploy(std::unique_ptr<ModelDeployImpBase> impl);
  ~ModelDeploy();

  ModelDeploy(const ModelDeploy&) = delete;
  ModelDeploy& operator=(const ModelDeploy&) = delete;
  ModelDeploy(ModelDeploy&&) = delete;
  ModelDeploy& operator=(ModelDeploy&&) = delete;

  void Init(const DeploySettings& settings);
  void LoadModel(const std::string& model_path);
  std::vector<float> Inference(const std::vector<float>& input_image);
  void RunBatchInference(const std::vector<std::string>& paths, const PipelineOptions& opt = {});

 private:
  ModelDeployImpBase& RequireImpl(const std::string& caller);

  std::unique_ptr<ModelDeployImpBase> m_impl;
};

}

#endif
