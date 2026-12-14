#ifndef CVMODELDEPLOY_MODEL_DEPLOY_H_
#define CVMODELDEPLOY_MODEL_DEPLOY_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "deploy/Tensor.h"

namespace deploy {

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
                 const std::vector<std::vector<int64_t>>& input_shapes = {});
  std::vector<TensorInfo> InputInfos() const;
  std::vector<TensorInfo> OutputInfos() const;
  std::vector<Tensor> Inference(std::vector<TensorView> inputs);

 private:
  std::unique_ptr<ModelDeployImpBase> m_impl;
};

}

#endif
