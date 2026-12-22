#include "model/ResNet50.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "common/CommonDefine.h"
#include "common/ImagenetLabels.h"
#include "model/ModelHelper.h"
#include "postprocess/Visualize.h"
#include "preprocess/ImagePreprocess.h"

namespace deploy {

namespace {

constexpr double kLabelMarginRatio = 0.03;

int Top1Index(const std::vector<float>& logits) {
  const auto max_iter = std::ranges::max_element(logits);
  if (max_iter == logits.end()) {
    throw std::runtime_error("inference returned empty output");
  }
  const int max_index = static_cast<int>(std::distance(logits.begin(), max_iter));
  if (max_index >= static_cast<int>(kImagenetLabels.size())) {
    throw std::runtime_error("predicted index out of label range: " + std::to_string(max_index));
  }
  return max_index;
}

}

std::string ResNet50Result::Format() const {
  std::ostringstream text;
  if (!source_id.empty()) {
    text << source_id << " -> ";
  }
  text << "predicted class index: " << class_index << "; predicted class name: " << class_name;
  if (!note.empty()) {
    text << '\n' << note;
  }
  return text.str();
}

ResNet50::ResNet50(const std::string& model_path, ResNet50Config config)
    : m_config(std::move(config)) {
  if (m_config.img_size < 1) {
    throw std::invalid_argument("ResNet50: img_size must be at least 1");
  }
  ValidateSaveDir(m_config.save_dir);
  m_model.LoadModel(model_path, {{1, kChannelNum, m_config.img_size, m_config.img_size}},
                    Precision::kFP32, m_config.engine_cache);
  const TensorInfo input = RequireImageInput(m_model);
  RequireClassOutputShape(m_model.OutputInfos().front().shape);
  m_input_shape = input.shape;
  if (!m_config.save_dir.empty()) {
    std::filesystem::create_directories(m_config.save_dir);
  }
}

ResNet50::~ResNet50() = default;

std::unique_ptr<FrameBase> ResNet50::PrepareFrame(const ImageInput& input) const {
  const bool keep_image = !m_config.save_dir.empty();
  cv::Mat image = ToCvMatBgr(input.image, keep_image);
  auto frame = std::make_unique<ResNet50Frame>();
  frame->source_id = input.source_id;
  frame->blob = ImagePreprocess::PreprocessImage(image, m_config.img_size, m_config.img_size);
  if (keep_image) {
    frame->image = std::move(image);
  }
  return frame;
}

std::unique_ptr<ResultBase> ResNet50::RunFrame(FrameBase& frame) {
  auto* typed = dynamic_cast<ResNet50Frame*>(&frame);
  if (typed == nullptr) {
    throw std::invalid_argument("ResNet50::RunFrame: expected ResNet50Frame");
  }
  const std::vector<float> logits = InferFloat(m_model, typed->blob, m_input_shape);
  auto result = std::make_unique<ResNet50Result>();
  result->source_id = typed->source_id;
  result->class_index = Top1Index(logits);
  result->class_name = kImagenetLabels[result->class_index];
  if (!typed->image.empty()) {
    result->note = SaveAnnotated(m_config.save_dir, typed->source_id, [typed, &result] {
      cv::Mat canvas = typed->image.clone();
      const int margin = static_cast<int>(std::lround(canvas.rows * kLabelMarginRatio));
      Visualize::DrawLabel(canvas, std::string(result->class_name), cv::Point(margin, margin),
                           cv::Scalar(0, 0, 255));
      return canvas;
    });
  }
  return result;
}

const std::vector<int64_t>& ResNet50::InputShape() const {
  return m_input_shape;
}

}
