#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "app/AppCommon.h"
#include "common/CocoLabels.h"
#include "common/CommonDefine.h"
#include "postprocess/Visualize.h"
#include "postprocess/YoloDetect.h"
#include "preprocess/Letterbox.h"

namespace {

constexpr int kDefaultImgSize = 640;
constexpr float kDefaultConf = 0.25f;
constexpr float kDefaultIou = 0.7f;
constexpr int kMaxDet = 300;
constexpr char kDefaultImage[] = "bus.jpg";
constexpr char kConfOption[] = "--conf";
constexpr char kIouOption[] = "--iou";

struct Task {
  float conf = kDefaultConf;
  float iou = kDefaultIou;
  int num_classes = 0;
  int num_anchors = 0;
  std::vector<std::string_view> class_names;
};

struct Context {
  deploy::ModelDeploy& model;
  std::vector<int64_t> input_shape;
  Task task;
  int img_size = kDefaultImgSize;
  std::filesystem::path save_dir;
};

struct Frame {
  std::string path;
  std::vector<float> blob;
  deploy::LetterboxInfo letterbox;
  cv::Size original_size;
  cv::Mat image;
};

struct FrameResult {
  std::string path;
  std::vector<deploy::Detection> detections;
  std::string note;
};

void PrintHelp(const char* program) {
  std::cout
      << "YoloV8Detect: YOLOv8 detection with TensorRT\n\n"
         "Usage:\n  "
      << program
      << " <onnx_model_path> [image_path ...] [options]\n\n"
         "Arguments:\n"
         "  onnx_model_path  ONNX model file (required)\n"
         "  image_path       Images to run (optional, default bus.jpg)\n\n"
         "Options:\n"
         "  --imgsz N        Model input size, default 640 (must match the onnx export size)\n"
         "  --conf F         Confidence threshold, default 0.25\n"
         "  --iou F          NMS IoU threshold, default 0.7\n"
         "  --save-dir DIR   Save annotated images to DIR, "
         "existing files are not overwritten\n"
         "  -h, --help       Show this help and exit\n\n"
         "One image runs directly, several images run through InferPipeline.\n\n"
         "Example:\n  "
      << program
      << " yolov8n.onnx assets/bus.jpg\n"
         "  "
      << program << " yolov8n.onnx a.jpg b.jpg c.jpg --save-dir runs/yolo" << std::endl;
}

void ResolveTask(const deploy::ModelDeploy& model, Task& task) {
  const std::vector<deploy::TensorInfo> output_infos = model.OutputInfos();
  const std::vector<int64_t>& shape = output_infos.front().shape;
  if (shape.size() != 3 || shape[0] != 1 || shape[1] <= deploy::YoloDetect::kBoxRows) {
    throw std::runtime_error("unsupported output " + deploy::ToString(shape) +
                             ": expected [1, 4 + classes, anchors] for YOLOv8 detection");
  }
  task.num_classes = static_cast<int>(shape[1]) - deploy::YoloDetect::kBoxRows;
  task.num_anchors = static_cast<int>(shape[2]);
  if (task.num_classes == static_cast<int>(coco_labels.size())) {
    task.class_names.assign(coco_labels.begin(), coco_labels.end());
  }
}

Frame LoadFrame(const std::string& path, const Context& context) {
  cv::Mat image = app::LoadImage(path);
  Frame frame;
  frame.path = path;
  frame.original_size = image.size();
  frame.blob = deploy::Letterbox::ToBlob(
      deploy::Letterbox::Resize(image, context.img_size, frame.letterbox));
  if (!context.save_dir.empty()) {
    frame.image = std::move(image);
  }
  return frame;
}

FrameResult RunFrame(const Context& context, Frame& frame) {
  const std::vector<float> output = app::InferFloat(context.model, frame.blob, context.input_shape);
  const Task& task = context.task;
  FrameResult result;
  result.path = frame.path;
  result.detections =
      deploy::YoloDetect::Decode(output, task.num_classes, task.num_anchors, frame.letterbox,
                                 frame.original_size, task.conf, task.iou, kMaxDet);
  if (!frame.image.empty()) {
    result.note = app::SaveAnnotated(context.save_dir, frame.path, [&frame, &result, &task] {
      cv::Mat canvas = frame.image.clone();
      deploy::Visualize::DrawDetections(canvas, result.detections, task.class_names);
      return canvas;
    });
  }
  return result;
}

void Report(const FrameResult& result, const Task& task) {
  std::ostringstream text;
  text << result.path << " -> " << result.detections.size()
       << (result.detections.size() == 1 ? " object" : " objects");
  for (const deploy::Detection& detection : result.detections) {
    text << "\n  " << deploy::Visualize::FormatLabel(detection, task.class_names) << " ["
         << std::lround(detection.x1) << ", " << std::lround(detection.y1) << ", "
         << std::lround(detection.x2) << ", " << std::lround(detection.y2) << ']';
  }
  std::cout << text.str() << std::endl;
  if (!result.note.empty()) {
    std::cout << result.note << std::endl;
  }
}

void RunSingle(const Context& context, const std::string& image_path) {
  Frame frame = LoadFrame(image_path, context);
  Report(RunFrame(context, frame), context.task);
}

void RunBatch(const Context& context, const std::vector<std::string>& image_paths) {
  std::vector<FrameResult> results;
  const app::BatchStats stats = app::RunBatch<Frame>(
      image_paths, [&context](const std::string& path) { return LoadFrame(path, context); },
      [&](Frame frame) { results.push_back(RunFrame(context, frame)); });
  for (const FrameResult& result : results) {
    Report(result, context.task);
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
    Task task;
    const app::Option options[] = {
        {kConfOption,
         [&task](const std::string& value) {
           task.conf = app::ParseThreshold(value, kConfOption);
         }},
        {kIouOption,
         [&task](const std::string& value) { task.iou = app::ParseThreshold(value, kIouOption); }},
    };
    app::CommandLine command_line = app::ParseArguments(argc, argv, kDefaultImgSize, options);
    if (command_line.image_paths.empty()) {
      command_line.image_paths.emplace_back(kDefaultImage);
    }

    std::cout << "Model: " << command_line.model_path << std::endl;
    deploy::ModelDeploy model;
    std::cout << "Building engine from ONNX ..." << std::endl;
    model.LoadModel(command_line.model_path,
                    {{1, kChannelNum, command_line.img_size, command_line.img_size}});
    const deploy::TensorInfo input = app::RequireImageInput(model);
    ResolveTask(model, task);
    if (!command_line.save_dir.empty()) {
      std::filesystem::create_directories(command_line.save_dir);
    }
    const Context context{model, input.shape, task, command_line.img_size, command_line.save_dir};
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
