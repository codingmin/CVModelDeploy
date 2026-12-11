#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "app/AppCommon.h"
#include "common/CommonDefine.h"
#include "common/ImagenetLabels.h"
#include "postprocess/Visualize.h"
#include "preprocess/ImagePreprocess.h"

namespace {

constexpr int kDefaultImgSize = 224;
constexpr double kLabelMarginRatio = 0.03;
constexpr char kDefaultImage[] = "fishOne.jpg";

struct Context {
  deploy::ModelDeploy& model;
  std::vector<int64_t> input_shape;
  int img_size = kDefaultImgSize;
  std::filesystem::path save_dir;
};

struct Frame {
  std::string path;
  std::vector<float> blob;
  cv::Mat image;
};

struct FrameResult {
  std::string path;
  int class_index = -1;
  std::string note;
};

void PrintHelp(const char* program) {
  std::cout << "ResNet50Classify: ImageNet classification with TensorRT\n\n"
               "Usage:\n  "
            << program
            << " <onnx_model_path> [image_path ...] [options]\n\n"
               "Arguments:\n"
               "  onnx_model_path  ONNX model file (required)\n"
               "  image_path       Images to run (optional, default fishOne.jpg)\n\n"
               "Options:\n"
               "  --imgsz N        Model input size, default 224\n"
               "  --save-dir DIR   Save annotated images to DIR, "
               "existing files are not overwritten\n"
               "  -h, --help       Show this help and exit\n\n"
               "One image runs directly, several images run through InferPipeline.\n\n"
               "Example:\n  "
            << program
            << " model.onnx assets/fishOne.jpg\n"
               "  "
            << program << " model.onnx a.jpg b.jpg c.jpg --save-dir runs/cls" << std::endl;
}

void RequireClassOutput(const deploy::ModelDeploy& model) {
  const std::vector<deploy::TensorInfo> output_infos = model.OutputInfos();
  const std::vector<int64_t>& shape = output_infos.front().shape;
  if (shape.size() > 2 || deploy::NumElements(shape) != imagenet_zh_labels.size()) {
    throw std::runtime_error("unsupported output " + deploy::ToString(shape) + ": expected [1, " +
                             std::to_string(imagenet_zh_labels.size()) +
                             "] for ImageNet classification");
  }
}

int Top1Index(const std::vector<float>& logits) {
  const auto max_iter = std::ranges::max_element(logits);
  if (max_iter == logits.end()) {
    throw std::runtime_error("inference returned empty output");
  }
  const int max_index = static_cast<int>(std::distance(logits.begin(), max_iter));
  if (max_index >= static_cast<int>(imagenet_zh_labels.size())) {
    throw std::runtime_error("predicted index out of label range: " + std::to_string(max_index));
  }
  return max_index;
}

Frame LoadFrame(const std::string& path, const Context& context) {
  cv::Mat image = app::LoadImage(path);
  Frame frame;
  frame.path = path;
  frame.blob = deploy::ImagePreprocess::PreprocessImage(image, context.img_size, context.img_size);
  if (!context.save_dir.empty()) {
    frame.image = std::move(image);
  }
  return frame;
}

FrameResult RunFrame(const Context& context, Frame& frame) {
  const std::vector<float> logits = app::InferFloat(context.model, frame.blob, context.input_shape);
  FrameResult result;
  result.path = frame.path;
  result.class_index = Top1Index(logits);
  if (!frame.image.empty()) {
    result.note = app::SaveAnnotated(context.save_dir, frame.path, [&frame, &result] {
      cv::Mat canvas = frame.image.clone();
      const int margin = static_cast<int>(std::lround(canvas.rows * kLabelMarginRatio));
      deploy::Visualize::DrawLabel(canvas, std::string(imagenet_zh_labels[result.class_index]),
                                   cv::Point(margin, margin), cv::Scalar(0, 0, 255));
      return canvas;
    });
  }
  return result;
}

void Report(const FrameResult& result) {
  std::cout << result.path << " -> predicted class index: " << result.class_index
            << "; predicted class name: " << imagenet_zh_labels[result.class_index] << std::endl;
  if (!result.note.empty()) {
    std::cout << result.note << std::endl;
  }
}

void RunSingle(const Context& context, const std::string& image_path) {
  Frame frame = LoadFrame(image_path, context);
  Report(RunFrame(context, frame));
}

void RunBatch(const Context& context, const std::vector<std::string>& image_paths) {
  std::vector<FrameResult> results;
  const app::BatchStats stats = app::RunBatch<Frame>(
      image_paths, [&context](const std::string& path) { return LoadFrame(path, context); },
      [&](Frame frame) { results.push_back(RunFrame(context, frame)); });
  for (const FrameResult& result : results) {
    Report(result);
  }
  app::PrintBatch(stats);
}

}

int main(int argc, char* argv[]) {
  if (app::HelpRequested(argc, argv)) {
    PrintHelp(argv[0]);
    return 0;
  }
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <onnx_model_path> [image_path ...] [options]\n"
              << "Run with -h for details." << std::endl;
    return 1;
  }

  try {
    app::CommandLine command_line = app::ParseArguments(argc, argv, kDefaultImgSize, {});
    if (command_line.image_paths.empty()) {
      command_line.image_paths.emplace_back(kDefaultImage);
    }

    std::cout << "Model: " << command_line.model_path << std::endl;
    deploy::ModelDeploy model;
    std::cout << "Building engine from ONNX ..." << std::endl;
    model.LoadModel(command_line.model_path,
                    {{1, kChannelNum, command_line.img_size, command_line.img_size}});
    const deploy::TensorInfo input = app::RequireImageInput(model);
    RequireClassOutput(model);
    if (!command_line.save_dir.empty()) {
      std::filesystem::create_directories(command_line.save_dir);
    }
    const Context context{model, input.shape, command_line.img_size, command_line.save_dir};
    if (command_line.image_paths.size() == 1) {
      RunSingle(context, command_line.image_paths.front());
    } else {
      RunBatch(context, command_line.image_paths);
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  } catch (...) {
    std::cerr << "error: unknown exception" << std::endl;
    return 1;
  }

  return 0;
}
