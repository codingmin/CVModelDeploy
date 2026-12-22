#include <exception>
#include <iostream>
#include <string>

#include "app/AppCommon.h"
#include "model/YoloV8.h"

namespace {

constexpr char kDefaultImage[] = "bus.jpg";
constexpr char kConfOption[] = "--conf";
constexpr char kIouOption[] = "--iou";
constexpr char kSaveTxtOption[] = "--save-txt";
constexpr char kFp16Flag[] = "--fp16";
constexpr char kNoEngineCacheFlag[] = "--no-engine-cache";
constexpr char kEngineCacheDirOption[] = "--engine-cache-dir";
constexpr char kOptLevelOption[] = "--opt-level";
constexpr char kNoCudaGraphFlag[] = "--no-cuda-graph";
constexpr char kGpuPreprocessFlag[] = "--gpu-preprocess";

void PrintHelp(const char* program) {
  std::cout
      << "YoloV8Detect: YOLOv8 detection with TensorRT\n\n"
         "Usage:\n  "
      << program
      << " <onnx_model_path> [image_path ...] [options]\n\n"
         "Arguments:\n"
         "  onnx_model_path  ONNX model file (required)\n"
         "  image_path       Images or directories to run (optional, default bus.jpg); a "
         "directory is expanded to its image files\n\n"
         "Options:\n"
         "  --imgsz N        Model input size, default 640 (must match the onnx export size)\n"
         "  --conf F         Confidence threshold, default 0.25\n"
         "  --iou F          NMS IoU threshold, default 0.7\n"
         "  --fp16           Build the engine with FP16 allowed (input and output stay FP32), "
         "default FP32\n"
         "  --engine-cache-dir DIR  Load / store the built engine in DIR (default: "
         "<onnx dir>/.cvmodeldeploy, then ~/.cache/cvmodeldeploy); the file name encodes "
         "onnx hash, precision, shape, GPU, TensorRT version\n"
         "  --no-engine-cache  Always rebuild the engine from ONNX\n"
         "  --no-cuda-graph  Call enqueueV3 every frame instead of replaying a CUDA graph "
         "captured after warmup\n"
         "  --opt-level N    TensorRT builder optimization level 0-5 (default 3; 5 searches "
         "more tactics, slower build, cached like any other engine)\n"
         "  --gpu-preprocess Run letterbox + normalize + HWC->CHW as a CUDA kernel writing "
         "straight into the engine input (same result as the CPU path)\n"
         "  --save-dir DIR   Save annotated images to DIR, "
         "existing files are not overwritten\n"
         "  --save-txt DIR   Save one YOLO label file per image to DIR (class cx cy w h conf, "
         "normalized, Ultralytics save_txt format), existing files are not overwritten\n"
         "  -h, --help       Show this help and exit\n\n"
         "One image runs directly, several images run through InferPipeline.\n\n"
         "Example:\n  "
      << program
      << " yolov8n.onnx bus.jpg\n"
         "  "
      << program
      << " yolov8n.onnx a.jpg b.jpg c.jpg --save-dir runs/yolo\n"
         "  "
      << program
      << " yolov8n.onnx images/ --save-txt runs/cpp\n"
         "  "
      << program << " yolov8n.onnx bus.jpg --fp16" << std::endl;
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
    deploy::YoloV8Config config;
    const app::Option options[] = {
        {kConfOption,
         [&config](const std::string& value) {
           config.conf = app::ParseThreshold(value, kConfOption);
         }},
        {kIouOption,
         [&config](const std::string& value) {
           config.iou = app::ParseThreshold(value, kIouOption);
         }},
        {kSaveTxtOption, [&config](const std::string& value) { config.save_txt_dir = value; }},
        {kEngineCacheDirOption,
         [&config](const std::string& value) { config.engine.engine_cache.dir = value; }},
        {kOptLevelOption,
         [&config](const std::string& value) {
           config.engine.builder_opt_level = app::ParseInt(value, kOptLevelOption);
         }},
    };
    const app::Flag flags[] = {
        {kFp16Flag, [&config] { config.engine.precision = deploy::Precision::kFP16; }},
        {kNoEngineCacheFlag, [&config] { config.engine.engine_cache.enabled = false; }},
        {kNoCudaGraphFlag, [&config] { config.runtime.cuda_graph = false; }},
        {kGpuPreprocessFlag, [&config] { config.gpu_preprocess = true; }},
    };
    app::CommandLine command_line =
        app::ParseArguments(argc, argv, deploy::YoloV8::kDefaultImgSize, options, flags);
    if (command_line.image_paths.empty()) {
      command_line.image_paths.emplace_back(kDefaultImage);
    }
    config.img_size = command_line.img_size;
    config.save_dir = command_line.save_dir;

    std::cout << "Model: " << command_line.model_path << std::endl;
    std::cout << "Loading engine (" << deploy::ToString(config.engine.precision) << ", builder opt "
              << config.engine.builder_opt_level << ", engine cache "
              << (config.engine.engine_cache.enabled ? "on" : "off") << ", cuda graph "
              << (config.runtime.cuda_graph ? "on" : "off") << ", gpu preprocess "
              << (config.gpu_preprocess ? "on" : "off") << ") ..." << std::endl;
    deploy::YoloV8 model(command_line.model_path, config);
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
