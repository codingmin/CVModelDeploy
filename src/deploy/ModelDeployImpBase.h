#ifndef LLMDEPLOY_MODEL_DEPLOY_IMP_BASE_H_
#define LLMDEPLOY_MODEL_DEPLOY_IMP_BASE_H_

#include <string>
#include <vector>

#include "deploy/ModelDeploy.h"

namespace deploy {

class ModelDeployImpBase {
 public:
  ModelDeployImpBase() = default;
  virtual ~ModelDeployImpBase() = default;

  ModelDeployImpBase(const ModelDeployImpBase&) = delete;
  ModelDeployImpBase& operator=(const ModelDeployImpBase&) = delete;
  ModelDeployImpBase(ModelDeployImpBase&&) = delete;
  ModelDeployImpBase& operator=(ModelDeployImpBase&&) = delete;

  virtual void Init(const DeploySettings& settings);

  virtual void LoadModel(const std::string& model_path) = 0;

  virtual std::vector<float> Inference(const std::vector<float>& input_image) = 0;
};

}

#endif
