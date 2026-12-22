#ifndef CVMODELDEPLOY_YOLO_V8_H_
#define CVMODELDEPLOY_YOLO_V8_H_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

#include "common/LetterboxInfo.h"
#include "deploy/ModelDeploy.h"
#include "model/IModel.h"
#include "postprocess/YoloDetect.h"

namespace deploy {

class GpuLetterbox;

struct YoloV8Config {
  int img_size = 640;
  float conf = 0.25f;
  float iou = 0.7f;
  int max_det = 300;
  EngineOptions engine;
  RuntimeOptions runtime;
  // Letterbox + normalize + HWC->CHW run as a CUDA kernel writing into the engine input buffer;
  // the frame carries the raw BGR image instead of the float blob.
  bool gpu_preprocess = false;
  std::filesystem::path save_dir;
  std::filesystem::path save_txt_dir;
};

struct YoloV8Frame : FrameBase {
  std::string source_id;
  std::vector<float> blob;
  LetterboxInfo letterbox;
  cv::Size original_size;
  cv::Mat image;
};

struct YoloV8Result : ResultBase {
  std::string source_id;
  std::vector<Detection> detections;
  std::vector<std::string_view> class_names;
  std::string note;

  std::string Format() const override;
};

class YoloV8 final : public IModel {
 public:
  static constexpr int kDefaultImgSize = 640;
  static constexpr float kDefaultConf = 0.25f;
  static constexpr float kDefaultIou = 0.7f;
  static constexpr int kDefaultMaxDet = 300;

  explicit YoloV8(const std::string& model_path, YoloV8Config config = {});
  ~YoloV8() override;

  std::unique_ptr<FrameBase> PrepareFrame(const ImageInput& input) const override;
  std::unique_ptr<ResultBase> RunFrame(FrameBase& frame) override;
  const std::vector<int64_t>& InputShape() const;
  const std::vector<std::string_view>& ClassNames() const;

 private:
  YoloV8Config m_config;
  ModelDeploy m_model;
  std::unique_ptr<GpuLetterbox> m_gpu_letterbox;
  std::vector<int64_t> m_input_shape;
  int m_num_classes = 0;
  int m_num_anchors = 0;
  std::vector<std::string_view> m_class_names;
};

}

#endif
