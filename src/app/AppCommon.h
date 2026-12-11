#ifndef LLMDEPLOY_APP_COMMON_H_
#define LLMDEPLOY_APP_COMMON_H_

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "core/InferPipeline.hpp"
#include "deploy/ModelDeploy.h"

namespace app {

inline constexpr int kWorkers = 8;
inline constexpr size_t kQueueCap = 16;

struct CommandLine {
  std::string model_path;
  std::vector<std::string> image_paths;
  int img_size = 0;
  std::filesystem::path save_dir;
};

struct Option {
  std::string name;
  std::function<void(const std::string& value)> apply;
};

bool HelpRequested(int argc, char* argv[]);
int ParseInt(const std::string& text, const std::string& name);
float ParseThreshold(const std::string& text, const std::string& name);
CommandLine ParseArguments(int argc, char* argv[], int default_img_size,
                           std::span<const Option> options);
deploy::TensorInfo RequireImageInput(const deploy::ModelDeploy& model);
std::vector<float> InferFloat(deploy::ModelDeploy& model, const std::vector<float>& blob,
                              const std::vector<int64_t>& shape);
cv::Mat LoadImage(const std::string& path);
std::string SaveAnnotated(const std::filesystem::path& dir, const std::string& source_path,
                          const std::function<cv::Mat()>& annotate);

struct BatchStats {
  size_t submitted = 0;
  size_t done = 0;
  double elapsed_ms = 0.0;
};

template <class Item, class LoadItem, class RunItem>
BatchStats RunBatch(const std::vector<std::string>& paths, const LoadItem& load,
                    const RunItem& run) {
  BatchStats stats;
  stats.submitted = paths.size();
  const auto start_time = std::chrono::steady_clock::now();
  deploy::InferPipeline<std::string, Item> pipeline;
  pipeline.SetPipe(kQueueCap);
  pipeline.SetProducer(kWorkers, [&load](const std::string& path) -> std::optional<Item> {
    try {
      return load(path);
    } catch (const std::exception&) {
      std::cout << "warn: decode failed, skip frame: " << path << std::endl;
      return std::nullopt;
    }
  });
  pipeline.SetConsumer([&run, &stats](Item item) {
    run(std::move(item));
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

void PrintBatch(const BatchStats& stats);

}

#endif
