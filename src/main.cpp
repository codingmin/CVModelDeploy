#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/CommonDefine.h"
#include "deploy/ModelDeploy.h"
#include "deploy/ModelDeployImpHelper.h"

namespace {

void PrintHelp(const char* program) {
  std::cout << "LLMDeploy: ResNet50 inference with TensorRT\n\n"
            << "Usage:\n  " << program << " <onnx_model_path> [image_path]\n\n"
            << "Arguments:\n"
            << "  onnx_model_path  ONNX model file (required)\n"
            << "  image_path       Image to classify (optional, default fishOne.jpg)\n\n"
            << "Options:\n"
            << "  -h, --help       Show this help and exit\n\n"
            << "Example:\n"
            << "  " << program << " model.onnx assets/fishOne.jpg" << std::endl;
}

}

int main(int argc, char* argv[]) {
  if (argc == 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
    PrintHelp(argv[0]);
    return 0;
  }
  if (argc != 2 && argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <onnx_model_path> [image_path]\n"
              << "Run with -h for details." << std::endl;
    return 1;
  }
  const std::string model_path = argv[1];
  const std::string image_path = (argc == 3) ? argv[2] : "fishOne.jpg";

  try {
    std::cout << "Loading model from: " << model_path << std::endl;

    deploy::ModelDeploy model_deploy;
    model_deploy.Init(deploy::DeploySettings{});
    model_deploy.LoadModel(model_path);

    const std::vector<float> preprocessed_image =
        deploy::ModelDeployImpHelper::PreprocessImage(image_path, kTargetH, kTargetW);

    const std::vector<float> result = model_deploy.Inference(preprocessed_image);
    if (result.empty()) {
      throw std::runtime_error("inference returned empty output");
    }
    const int max_index =
        static_cast<int>(std::distance(result.begin(), std::ranges::max_element(result)));
    if (static_cast<size_t>(max_index) >= imagenet_zh_labels.size()) {
      throw std::runtime_error("predicted index out of label range: " + std::to_string(max_index));
    }
    std::cout << "Predicted class index: " << max_index
              << "; predicted class name: " << imagenet_zh_labels[max_index] << std::endl;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  } catch (...) {
    std::cerr << "error: unknown exception" << std::endl;
    return 1;
  }

  return 0;
}
