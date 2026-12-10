#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/CommonDefine.h"
#include "core/InferPipeline.hpp"
#include "deploy/ModelDeploy.h"
#include "preprocess/ImagePreprocess.hpp"

namespace {

constexpr int kWorkers = 8;
constexpr size_t kQueueCap = 16;

struct Frame {
  std::string path;
  std::vector<float> blob;
};

struct FrameResult {
  std::string path;
  int class_index = -1;
};

void PrintHelp(const char* program) {
  std::cout << "LLMDeploy: ResNet50 inference with TensorRT\n\n"
            << "Usage:\n  " << program << " <onnx_model_path> [image_path ...]\n\n"
            << "Arguments:\n"
            << "  onnx_model_path  ONNX model file (required)\n"
            << "  image_path       Images to classify (optional, default fishOne.jpg)\n\n"
            << "Options:\n"
            << "  -h, --help       Show this help and exit\n\n"
            << "One image runs directly, several images run through InferPipeline.\n\n"
            << "Example:\n"
            << "  " << program << " model.onnx assets/fishOne.jpg\n"
            << "  " << program << " model.onnx a.jpg b.jpg c.jpg" << std::endl;
}

deploy::TensorInfo RequireClassifierInput(const deploy::ModelDeploy& model) {
  const std::vector<deploy::TensorInfo> input_infos = model.InputInfos();
  const std::vector<deploy::TensorInfo> output_infos = model.OutputInfos();
  if (input_infos.size() != 1 || output_infos.size() != 1) {
    throw std::runtime_error("this example needs a model with one input and one output");
  }
  const deploy::TensorInfo& input = input_infos.front();
  if (input.dtype != deploy::DType::kF32 || input.shape.size() != 4 || input.shape[1] != 3) {
    throw std::runtime_error("this example needs an f32 NCHW input with 3 channels");
  }
  if (deploy::NumElements(output_infos.front().shape) != imagenet_zh_labels.size()) {
    throw std::runtime_error("this example needs an output with 1000 classes");
  }
  return input;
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

std::vector<float> InferFloat(deploy::ModelDeploy& model, const std::vector<float>& blob,
                              const std::vector<int64_t>& shape) {
  std::vector<deploy::Tensor> outputs = model.Inference({deploy::MakeTensorView(blob, shape)});
  return deploy::FromTensor<float>(outputs.front());
}

void PrintPrediction(const std::string& path, int class_index) {
  std::cout << path << " -> predicted class index: " << class_index
            << "; predicted class name: " << imagenet_zh_labels[class_index] << std::endl;
}

void RunSingle(deploy::ModelDeploy& model, const deploy::TensorInfo& input,
               const std::string& image_path) {
  const std::vector<float> blob = deploy::ImagePreprocess::PreprocessImage(
      image_path, static_cast<int>(input.shape[2]), static_cast<int>(input.shape[3]));
  PrintPrediction(image_path, Top1Index(InferFloat(model, blob, input.shape)));
}

void RunBatch(deploy::ModelDeploy& model, const deploy::TensorInfo& input,
              const std::vector<std::string>& image_paths) {
  const int target_h = static_cast<int>(input.shape[2]);
  const int target_w = static_cast<int>(input.shape[3]);
  const std::vector<int64_t> input_shape = input.shape;
  std::vector<FrameResult> results;

  const auto start_time = std::chrono::steady_clock::now();
  deploy::InferPipeline<std::string, Frame> pipeline;
  pipeline.SetPipe(kQueueCap);
  pipeline.SetProducer(
      kWorkers, [target_h, target_w](const std::string& path) -> std::optional<Frame> {
        try {
          return Frame{path, deploy::ImagePreprocess::PreprocessImage(path, target_h, target_w)};
        } catch (const std::exception&) {
          std::cout << "warn: decode failed, skip frame: " << path << std::endl;
          return std::nullopt;
        }
      });
  pipeline.SetConsumer([&model, &results, input_shape](Frame frame) {
    results.push_back({frame.path, Top1Index(InferFloat(model, frame.blob, input_shape))});
  });
  pipeline.Start();
  for (const std::string& path : image_paths) {
    pipeline.Submit(path);
  }
  pipeline.WaitStop();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time)
          .count();

  for (const FrameResult& result : results) {
    PrintPrediction(result.path, result.class_index);
  }
  std::cout << "[Batch] " << results.size() << "/" << image_paths.size() << " images in "
            << elapsed_ms << " ms (" << results.size() * 1000.0 / elapsed_ms << " img/s)"
            << std::endl;
}

}

int main(int argc, char* argv[]) {
  if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
    PrintHelp(argv[0]);
    return 0;
  }
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <onnx_model_path> [image_path ...]\n"
              << "Run with -h for details." << std::endl;
    return 1;
  }
  const std::string model_path = argv[1];
  std::vector<std::string> image_paths(argv + 2, argv + argc);
  if (image_paths.empty()) {
    image_paths.emplace_back("fishOne.jpg");
  }

  try {
    std::cout << "Model: " << model_path << std::endl;
    deploy::ModelDeploy model;
    std::cout << "Building engine from ONNX ..." << std::endl;
    model.LoadModel(model_path, {{1, kChannelNum, kTargetH, kTargetW}});
    const deploy::TensorInfo input = RequireClassifierInput(model);
    if (image_paths.size() == 1) {
      RunSingle(model, input, image_paths.front());
    } else {
      RunBatch(model, input, image_paths);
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
