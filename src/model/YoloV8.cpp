#include "model/YoloV8.h"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "common/CocoLabels.h"
#include "common/CommonDefine.h"
#include "model/ModelHelper.h"
#include "postprocess/Visualize.h"
#include "preprocess/GpuLetterbox.h"
#include "preprocess/Letterbox.h"

namespace deploy {

namespace {

void AppendNote(std::string& note, const std::string& line) {
  if (!note.empty()) {
    note += '\n';
  }
  note += line;
}

}

std::string YoloV8Result::Format() const {
  std::ostringstream text;
  if (!source_id.empty()) {
    text << source_id << " -> ";
  }
  text << detections.size() << (detections.size() == 1 ? " object" : " objects");
  for (const Detection& detection : detections) {
    text << "\n  " << Visualize::FormatLabel(detection, class_names) << " ["
         << std::lround(detection.x1) << ", " << std::lround(detection.y1) << ", "
         << std::lround(detection.x2) << ", " << std::lround(detection.y2) << ']';
  }
  if (!note.empty()) {
    text << '\n' << note;
  }
  return text.str();
}

YoloV8::YoloV8(const std::string& model_path, YoloV8Config config) : m_config(std::move(config)) {
  if (m_config.img_size < 1) {
    throw std::invalid_argument("YoloV8: img_size must be at least 1");
  }
  if (!(m_config.conf >= 0.0f && m_config.conf <= 1.0f)) {
    throw std::invalid_argument("YoloV8: conf must be between 0 and 1");
  }
  if (!(m_config.iou >= 0.0f && m_config.iou <= 1.0f)) {
    throw std::invalid_argument("YoloV8: iou must be between 0 and 1");
  }
  if (m_config.max_det < 1) {
    throw std::invalid_argument("YoloV8: max_det must be at least 1");
  }
  if (m_config.engine.precision != Precision::kFP32 &&
      m_config.engine.precision != Precision::kFP16) {
    throw std::invalid_argument("YoloV8: unsupported precision");
  }
  if (m_config.engine.builder_opt_level < kMinBuilderOptimizationLevel ||
      m_config.engine.builder_opt_level > kMaxBuilderOptimizationLevel) {
    throw std::invalid_argument("YoloV8: builder_opt_level must be between 0 and 5");
  }
  ValidateSaveDir(m_config.save_dir);
  ValidateSaveDir(m_config.save_txt_dir, "save_txt_dir");
  m_model.LoadModel(model_path, {{1, kChannelNum, m_config.img_size, m_config.img_size}},
                    m_config.engine, m_config.runtime);
  const TensorInfo input = RequireImageInput(m_model);
  const std::vector<TensorInfo> output_infos = m_model.OutputInfos();
  const std::vector<int64_t>& shape = output_infos.front().shape;
  RequireDetectionOutputShape(shape);
  m_input_shape = input.shape;
  m_num_classes = static_cast<int>(shape[1]) - YoloDetect::kBoxRows;
  m_num_anchors = static_cast<int>(shape[2]);
  if (m_num_classes == static_cast<int>(coco_labels.size())) {
    m_class_names.assign(coco_labels.begin(), coco_labels.end());
  }
  if (m_config.gpu_preprocess) {
    m_gpu_letterbox = std::make_unique<GpuLetterbox>(m_config.img_size);
  }
  if (!m_config.save_dir.empty()) {
    std::filesystem::create_directories(m_config.save_dir);
  }
  if (!m_config.save_txt_dir.empty()) {
    std::filesystem::create_directories(m_config.save_txt_dir);
  }
}

YoloV8::~YoloV8() = default;

std::unique_ptr<FrameBase> YoloV8::PrepareFrame(const ImageInput& input) const {
  const bool keep_image = m_config.gpu_preprocess || !m_config.save_dir.empty();
  cv::Mat image = ToCvMatBgr(input.image, keep_image);
  auto frame = std::make_unique<YoloV8Frame>();
  frame->source_id = input.source_id;
  frame->original_size = image.size();
  if (m_config.gpu_preprocess) {
    (void)Letterbox::ScaledSize(image.size(), m_config.img_size, frame->letterbox);
    frame->image = std::move(image);
    return frame;
  }
  frame->blob = Letterbox::ToBlob(Letterbox::Resize(image, m_config.img_size, frame->letterbox));
  if (keep_image) {
    frame->image = std::move(image);
  }
  return frame;
}

std::unique_ptr<ResultBase> YoloV8::RunFrame(FrameBase& frame) {
  auto* typed = dynamic_cast<YoloV8Frame*>(&frame);
  if (typed == nullptr) {
    throw std::invalid_argument("YoloV8::RunFrame: expected YoloV8Frame");
  }
  std::span<const float> output;
  if (m_config.gpu_preprocess) {
    const TensorView input = m_model.DeviceInputView(0);
    m_gpu_letterbox->Run(typed->image, input.data, m_model.Stream());
    output = InferFloatSpan(m_model, input);
  } else {
    output = InferFloatSpan(m_model, typed->blob, m_input_shape);
  }
  auto result = std::make_unique<YoloV8Result>();
  result->source_id = typed->source_id;
  result->detections =
      YoloDetect::Decode(output, m_num_classes, m_num_anchors, typed->letterbox,
                         typed->original_size, m_config.conf, m_config.iou, m_config.max_det);
  result->class_names = m_class_names;
  if (!m_config.save_dir.empty()) {
    AppendNote(result->note,
               SaveAnnotated(m_config.save_dir, typed->source_id, [this, typed, &result] {
                 cv::Mat canvas = typed->image.clone();
                 Visualize::DrawDetections(canvas, result->detections, m_class_names);
                 return canvas;
               }));
  }
  if (!m_config.save_txt_dir.empty()) {
    AppendNote(result->note,
               SaveText(m_config.save_txt_dir, typed->source_id,
                        YoloDetect::ToLabelFile(result->detections, typed->original_size)));
  }
  return result;
}

const std::vector<int64_t>& YoloV8::InputShape() const {
  return m_input_shape;
}

const std::vector<std::string_view>& YoloV8::ClassNames() const {
  return m_class_names;
}

}
