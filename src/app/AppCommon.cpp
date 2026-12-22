#include "app/AppCommon.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "core/InferPipeline.hpp"

namespace app {

namespace {

constexpr std::string_view kImageExtensions[] = {".jpg", ".jpeg", ".png", ".bmp",
                                                 ".tif", ".tiff", ".webp"};

bool IsImageFile(const std::filesystem::path& path) {
  std::string extension = path.extension().string();
  std::ranges::transform(extension, extension.begin(),
                         [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return std::ranges::find(kImageExtensions, extension) != std::end(kImageExtensions);
}

std::vector<std::string> ExpandDirectories(const std::vector<std::string>& paths) {
  std::vector<std::string> expanded;
  for (const std::string& path : paths) {
    if (!std::filesystem::is_directory(path)) {
      expanded.push_back(path);
      continue;
    }
    std::vector<std::string> images;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(path)) {
      if (entry.is_regular_file() && IsImageFile(entry.path())) {
        images.push_back(entry.path().string());
      }
    }
    if (images.empty()) {
      throw std::runtime_error("no images found in directory: " + path);
    }
    std::ranges::sort(images);
    expanded.insert(expanded.end(), images.begin(), images.end());
  }
  return expanded;
}

deploy::ImageInput MakeImageInput(const cv::Mat& image, const std::string& path) {
  deploy::ImageInput input;
  input.image.data = image.data;
  input.image.width = image.cols;
  input.image.height = image.rows;
  input.image.channels = image.channels();
  input.image.step = image.step;
  input.image.format = deploy::PixelFormat::kBGR8;
  input.source_id = path;
  return input;
}

}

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
                           std::span<const Option> options, std::span<const Flag> flags) {
  CommandLine command_line;
  command_line.img_size = default_img_size;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--", 0) != 0) {
      positional.push_back(arg);
      continue;
    }
    const auto flag = std::ranges::find(flags, arg, &Flag::name);
    if (flag != flags.end()) {
      flag->apply();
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
  command_line.image_paths = ExpandDirectories({positional.begin() + 1, positional.end()});
  return command_line;
}

std::unique_ptr<deploy::ResultBase> RunSingle(deploy::IModel& model, const std::string& path) {
  const cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
  if (image.empty()) {
    throw std::runtime_error("Failed to read image: " + path);
  }
  std::unique_ptr<deploy::FrameBase> frame = model.PrepareFrame(MakeImageInput(image, path));
  if (frame == nullptr) {
    throw std::runtime_error("PrepareFrame returned null: " + path);
  }
  std::unique_ptr<deploy::ResultBase> result = model.RunFrame(*frame);
  if (result == nullptr) {
    throw std::runtime_error("RunFrame returned null: " + path);
  }
  return result;
}

BatchStats RunBatch(deploy::IModel& model, const std::vector<std::string>& paths,
                    std::vector<std::unique_ptr<deploy::ResultBase>>& results, int workers,
                    size_t queue_cap) {
  if (workers < 1) {
    throw std::invalid_argument("RunBatch: workers must be at least 1");
  }
  results.clear();
  BatchStats stats;
  stats.submitted = paths.size();
  const auto start_time = std::chrono::steady_clock::now();
  deploy::InferPipeline<std::string, std::unique_ptr<deploy::FrameBase>> pipeline;
  pipeline.SetPipe(queue_cap);
  pipeline.SetProducer(
      static_cast<size_t>(workers),
      [&model](const std::string& path) -> std::optional<std::unique_ptr<deploy::FrameBase>> {
        const cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
        if (image.empty()) {
          std::cout << "warn: decode failed, skip frame: " << path << std::endl;
          return std::nullopt;
        }
        std::unique_ptr<deploy::FrameBase> frame = model.PrepareFrame(MakeImageInput(image, path));
        if (frame == nullptr) {
          throw std::runtime_error("PrepareFrame returned null: " + path);
        }
        return frame;
      });
  pipeline.SetConsumer([&model, &results, &stats](std::unique_ptr<deploy::FrameBase> frame) {
    std::unique_ptr<deploy::ResultBase> result = model.RunFrame(*frame);
    if (result == nullptr) {
      throw std::runtime_error("RunFrame returned null");
    }
    results.push_back(std::move(result));
    ++stats.done;
  });
  pipeline.Start();
  for (const std::string& path : paths) {
    pipeline.Submit(path);
  }
  pipeline.WaitStop();
  stats.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time)
          .count();
  return stats;
}

void Report(const deploy::ResultBase& result) {
  std::cout << result.Format() << std::endl;
}

void PrintBatch(const BatchStats& stats) {
  const double throughput = stats.elapsed_ms > 0.0 ? stats.done * 1000.0 / stats.elapsed_ms : 0.0;
  std::cout << "[Batch] " << stats.done << "/" << stats.submitted << " images in "
            << stats.elapsed_ms << " ms (" << throughput << " img/s)" << std::endl;
}

void RunModel(deploy::IModel& model, const std::vector<std::string>& image_paths) {
  if (image_paths.empty()) {
    return;
  }
  if (image_paths.size() == 1) {
    const std::unique_ptr<deploy::ResultBase> result = RunSingle(model, image_paths.front());
    Report(*result);
    return;
  }
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  const BatchStats stats = RunBatch(model, image_paths, results);
  for (const std::unique_ptr<deploy::ResultBase>& result : results) {
    Report(*result);
  }
  PrintBatch(stats);
}

}
