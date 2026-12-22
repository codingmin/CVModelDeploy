#ifndef CVMODELDEPLOY_RESNET50_H_
#define CVMODELDEPLOY_RESNET50_H_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

#include "deploy/ModelDeploy.h"
#include "model/IModel.h"

namespace deploy {

struct ResNet50Config {
  int img_size = 224;
  EngineOptions engine;
  RuntimeOptions runtime;
  std::filesystem::path save_dir;
};

struct ResNet50Frame : FrameBase {
  std::string source_id;
  std::vector<float> blob;
  cv::Mat image;
};

struct ResNet50Result : ResultBase {
  std::string source_id;
  int class_index = -1;
  std::string_view class_name;
  std::string note;

  std::string Format() const override;
};

class ResNet50 final : public IModel {
 public:
  static constexpr int kDefaultImgSize = 224;

  explicit ResNet50(const std::string& model_path, ResNet50Config config = {});
  ~ResNet50() override;

  std::unique_ptr<FrameBase> PrepareFrame(const ImageInput& input) const override;
  std::unique_ptr<ResultBase> RunFrame(FrameBase& frame) override;
  const std::vector<int64_t>& InputShape() const;

 private:
  ResNet50Config m_config;
  ModelDeploy m_model;
  std::vector<int64_t> m_input_shape;
};

}

#endif
