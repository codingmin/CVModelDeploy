#include <exception>
#include <iostream>
#include <string>

#include "app/AppCommon.h"
#include "model/ResNet50.h"

namespace {

constexpr char kDefaultImage[] = "fishOne.jpg";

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
    app::CommandLine command_line =
        app::ParseArguments(argc, argv, deploy::ResNet50::kDefaultImgSize, {});
    if (command_line.image_paths.empty()) {
      command_line.image_paths.emplace_back(kDefaultImage);
    }

    std::cout << "Model: " << command_line.model_path << std::endl;
    std::cout << "Building engine from ONNX ..." << std::endl;
    deploy::ResNet50Config config;
    config.img_size = command_line.img_size;
    config.save_dir = command_line.save_dir;
    deploy::ResNet50 model(command_line.model_path, config);
    app::RunModel(model, command_line.image_paths);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << std::endl;
    return 1;
  } catch (...) {
    std::cerr << "error: unknown exception" << std::endl;
    return 1;
  }

  return 0;
}
