#include "model/ModelHelper.h"

#include <fstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common/CommonDefine.h"
#include "common/ImagenetLabels.h"
#include "postprocess/YoloDetect.h"

namespace deploy {

TensorInfo RequireImageInput(const ModelDeploy& model) {
  const std::vector<TensorInfo> input_infos = model.InputInfos();
  const std::vector<TensorInfo> output_infos = model.OutputInfos();
  if (input_infos.size() != 1 || output_infos.size() != 1) {
    throw std::runtime_error("this example needs a model with one input and one output");
  }
  const TensorInfo& input = input_infos.front();
  if (input.dtype != DType::kF32 || input.shape.size() != 4 || input.shape[1] != 3) {
    throw std::runtime_error("this example needs an f32 NCHW input with 3 channels");
  }
  if (output_infos.front().dtype != DType::kF32) {
    throw std::runtime_error(
        "this example needs an f32 output, export the model without half precision");
  }
  return input;
}

void RequireClassOutputShape(const std::vector<int64_t>& shape) {
  const int64_t classes = static_cast<int64_t>(kImagenetLabels.size());
  const bool valid_1d = shape.size() == 1 && shape[0] == classes;
  const bool valid_2d = shape.size() == 2 && shape[0] == 1 && shape[1] == classes;
  if (!valid_1d && !valid_2d) {
    throw std::runtime_error("unsupported output " + ToString(shape) + ": expected [1, " +
                             std::to_string(kImagenetLabels.size()) +
                             "] for ImageNet classification");
  }
}

void RequireDetectionOutputShape(const std::vector<int64_t>& shape) {
  if (shape.size() != 3 || shape[0] != 1 || shape[1] <= YoloDetect::kBoxRows || shape[2] <= 0) {
    throw std::runtime_error("unsupported output " + ToString(shape) +
                             ": expected [1, 4 + classes, anchors] for YOLOv8 detection");
  }
}

std::vector<float> InferFloat(ModelDeploy& model, const std::vector<float>& blob,
                              const std::vector<int64_t>& shape) {
  std::vector<Tensor> outputs = model.Inference({MakeTensorView(blob, shape)});
  return FromTensor<float>(outputs.front());
}

std::span<const float> InferFloatSpan(ModelDeploy& model, const std::vector<float>& blob,
                                      const std::vector<int64_t>& shape) {
  return InferFloatSpan(model, MakeTensorView(blob, shape));
}

std::span<const float> InferFloatSpan(ModelDeploy& model, const TensorView& input) {
  const std::vector<TensorView> outputs = model.InferViews({input});
  if (outputs.size() != 1 || outputs.front().dtype != DType::kF32 ||
      outputs.front().data == nullptr) {
    throw std::runtime_error("this example needs a model with one f32 output tensor");
  }
  const TensorView& output = outputs.front();
  return {static_cast<const float*>(output.data), NumElements(output.shape)};
}

cv::Mat ToCvMatBgr(const ImageView& view, bool own_copy) {
  if (view.data == nullptr) {
    throw std::invalid_argument("ImageView: data is null");
  }
  if (view.width <= 0 || view.height <= 0) {
    throw std::invalid_argument("ImageView: width and height must be positive");
  }
  if (view.channels != kChannelNum) {
    throw std::invalid_argument("ImageView: expected 3 channels, got " +
                                std::to_string(view.channels));
  }
  const size_t min_step = static_cast<size_t>(view.width) * static_cast<size_t>(view.channels);
  const size_t step = view.step == 0 ? min_step : view.step;
  if (step < min_step) {
    throw std::invalid_argument("ImageView: step is smaller than row width in bytes");
  }
  cv::Mat wrapped(view.height, view.width, CV_8UC3, const_cast<uint8_t*>(view.data), step);
  switch (view.format) {
    case PixelFormat::kBGR8:
      return own_copy ? wrapped.clone() : wrapped;
    case PixelFormat::kRGB8: {
      cv::Mat bgr;
      cv::cvtColor(wrapped, bgr, cv::COLOR_RGB2BGR);
      return bgr;
    }
    default:
      throw std::invalid_argument("ImageView: unsupported pixel format");
  }
}

namespace {

std::filesystem::path SourceFileName(const std::string& source_id, const char* context) {
  const std::filesystem::path name = std::filesystem::path(source_id).filename();
  if (name.empty() || name == "." || name == "..") {
    throw std::invalid_argument(std::string(context) +
                                ": source_id cannot produce a valid filename: " + source_id);
  }
  return name;
}

}

void ValidateSaveDir(const std::filesystem::path& dir, const std::string& name) {
  if (!dir.empty() && std::filesystem::exists(dir) && !std::filesystem::is_directory(dir)) {
    throw std::runtime_error(name + " is not a directory: " + dir.string());
  }
}

std::string SaveAnnotated(const std::filesystem::path& dir, const std::string& source_id,
                          const std::function<cv::Mat()>& annotate) {
  std::filesystem::path name = SourceFileName(source_id, "SaveAnnotated");
  if (name.extension().empty()) {
    name += ".jpg";
  }
  const std::filesystem::path target = dir / name;
  if (std::filesystem::exists(target)) {
    return "warn: already exists, not overwritten: " + target.string();
  }
  if (!cv::imwrite(target.string(), annotate())) {
    throw std::runtime_error("Failed to write image: " + target.string());
  }
  return "saved: " + target.string();
}

std::string SaveText(const std::filesystem::path& dir, const std::string& source_id,
                     const std::string& text) {
  const std::filesystem::path name = SourceFileName(source_id, "SaveText");
  const std::filesystem::path target = dir / (name.stem().string() + ".txt");
  if (std::filesystem::exists(target)) {
    return "warn: already exists, not overwritten: " + target.string();
  }
  std::ofstream out(target, std::ios::binary | std::ios::trunc);
  out << text;
  out.flush();
  if (!out) {
    throw std::runtime_error("Failed to write text: " + target.string());
  }
  return "saved: " + target.string();
}

}
