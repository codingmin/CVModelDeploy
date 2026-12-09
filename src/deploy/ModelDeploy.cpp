#include "deploy/ModelDeploy.h"

#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/CommonDefine.h"
#include "core/InferPipeline.h"
#include "deploy/ModelDeployImpBase.h"
#include "deploy/ModelDeployImpHelper.h"
#include "deploy/ModelDeployImpTensorRT.h"

namespace deploy {

ModelDeploy::ModelDeploy() = default;

ModelDeploy::ModelDeploy(std::unique_ptr<ModelDeployImpBase> impl) : m_impl(std::move(impl)) {}

ModelDeploy::~ModelDeploy() = default;

void ModelDeploy::Init(const DeploySettings& settings) {
  if (m_impl) {
    throw std::logic_error("ModelDeploy::Init: Init can be called only once");
  }
  std::unique_ptr<ModelDeployImpBase> impl;
  switch (settings.framework) {
    case Framework::kTensorRT:
      impl = std::make_unique<ModelDeployImpTensorRT>();
      break;
    default:
      throw std::invalid_argument("ModelDeploy::Init: unsupported framework " +
                                  std::to_string(static_cast<int>(settings.framework)));
  }
  impl->Init(settings);
  m_impl = std::move(impl);
}

void ModelDeploy::LoadModel(const std::string& model_path) {
  RequireImpl("LoadModel").LoadModel(model_path);
}

std::vector<float> ModelDeploy::Inference(const std::vector<float>& input_image) {
  return RequireImpl("Inference").Inference(input_image);
}

void ModelDeploy::RunBatchInference(const std::vector<std::string>& paths,
                                    const PipelineOptions& opt) {
  ModelDeployImpBase& impl = RequireImpl("RunBatchInference");
  InferPipeline<std::string, std::vector<float>> pipeline;
  pipeline.SetPipe(opt.queue_cap);
  pipeline.SetProducer(static_cast<size_t>(opt.workers),
                       [](const std::string& path) -> std::optional<std::vector<float>> {
                         try {
                           return ModelDeployImpHelper::PreprocessImage(path, kTargetH, kTargetW);
                         } catch (...) {
                           std::cout << "warn: decode failed, skip frame: " << path << std::endl;
                           return std::nullopt;
                         }
                       });
  pipeline.SetConsumer([&impl, &opt](std::vector<float> blob) {
    const std::vector<float> result = impl.Inference(blob);
    if (opt.on_result) {
      opt.on_result(result);
    }
  });
  pipeline.Start();
  for (const auto& path : paths) {
    pipeline.Submit(path);
  }
  pipeline.WaitStop();
}

ModelDeployImpBase& ModelDeploy::RequireImpl(const std::string& caller) {
  if (!m_impl) {
    throw std::logic_error("ModelDeploy::" + caller + ": call Init first");
  }
  return *m_impl;
}

}
