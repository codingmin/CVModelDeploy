#include "app/AppCommon.h"

#include <algorithm>

#include <opencv2/imgcodecs.hpp>

namespace app {

bool HelpRequested(int argc, char* argv[]) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      return true;
    }
  }
  return false;
}

int ParseInt(const std::string& text, const std::string& name) {
  try {
    size_t used = 0;
    const int value = std::stoi(text, &used);
    if (used != text.size() || value < 1) {
      throw std::invalid_argument(text);
    }
    return value;
  } catch (const std::exception&) {
    throw std::runtime_error("invalid value for " + name + ": " + text +
                             " (expected an integer >= 1)");
  }
}

float ParseThreshold(const std::string& text, const std::string& name) {
  try {
    size_t used = 0;
    const float value = std::stof(text, &used);
    if (used != text.size() || !(value >= 0.0f && value <= 1.0f)) {
      throw std::invalid_argument(text);
    }
    return value;
  } catch (const std::exception&) {
    throw std::runtime_error("invalid value for " + name + ": " + text +
                             " (expected a number between 0 and 1)");
  }
}

CommandLine ParseArguments(int argc, char* argv[], int default_img_size,
                           std::span<const Option> options) {
  CommandLine command_line;
  command_line.img_size = default_img_size;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--", 0) != 0) {
      positional.push_back(arg);
      continue;
    }
    const auto option = std::ranges::find(options, arg, &Option::name);
    const bool common = arg == "--imgsz" || arg == "--save-dir";
    if (!common && option == options.end()) {
      throw std::runtime_error("unknown option: " + arg);
    }
    if (i + 1 >= argc) {
      throw std::runtime_error("option " + arg + " needs a value");
    }
    const std::string value = argv[++i];
    if (arg == "--imgsz") {
      command_line.img_size = ParseInt(value, arg);
    } else if (arg == "--save-dir") {
      command_line.save_dir = value;
    } else {
      option->apply(value);
    }
  }
  if (positional.empty()) {
    throw std::runtime_error("onnx_model_path is required");
  }
  if (std::filesystem::exists(command_line.save_dir) &&
      !std::filesystem::is_directory(command_line.save_dir)) {
    throw std::runtime_error("--save-dir is not a directory: " + command_line.save_dir.string());
  }
  command_line.model_path = positional.front();
  command_line.image_paths.assign(positional.begin() + 1, positional.end());
  return command_line;
}

deploy::TensorInfo RequireImageInput(const deploy::ModelDeploy& model) {
  const std::vector<deploy::TensorInfo> input_infos = model.InputInfos();
  const std::vector<deploy::TensorInfo> output_infos = model.OutputInfos();
  if (input_infos.size() != 1 || output_infos.size() != 1) {
    throw std::runtime_error("this example needs a model with one input and one output");
  }
  const deploy::TensorInfo& input = input_infos.front();
  if (input.dtype != deploy::DType::kF32 || input.shape.size() != 4 || input.shape[1] != 3) {
    throw std::runtime_error("this example needs an f32 NCHW input with 3 channels");
  }
  if (output_infos.front().dtype != deploy::DType::kF32) {
    throw std::runtime_error(
        "this example needs an f32 output, export the model without half precision");
  }
  return input;
}

std::vector<float> InferFloat(deploy::ModelDeploy& model, const std::vector<float>& blob,
                              const std::vector<int64_t>& shape) {
  std::vector<deploy::Tensor> outputs = model.Inference({deploy::MakeTensorView(blob, shape)});
  return deploy::FromTensor<float>(outputs.front());
}

cv::Mat LoadImage(const std::string& path) {
  cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
  if (image.empty()) {
    throw std::runtime_error("Failed to read image: " + path);
  }
  return image;
}

std::string SaveAnnotated(const std::filesystem::path& dir, const std::string& source_path,
                          const std::function<cv::Mat()>& annotate) {
  const std::filesystem::path target = dir / std::filesystem::path(source_path).filename();
  if (std::filesystem::exists(target)) {
    return "warn: already exists, not overwritten: " + target.string();
  }
  if (!cv::imwrite(target.string(), annotate())) {
    throw std::runtime_error("Failed to write image: " + target.string());
  }
  return "saved: " + target.string();
}

void PrintBatch(const BatchStats& stats) {
  std::cout << "[Batch] " << stats.done << "/" << stats.submitted << " images in "
            << stats.elapsed_ms << " ms (" << stats.done * 1000.0 / stats.elapsed_ms << " img/s)"
            << std::endl;
}

}
