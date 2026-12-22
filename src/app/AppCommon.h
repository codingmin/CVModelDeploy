#ifndef CVMODELDEPLOY_APP_COMMON_H_
#define CVMODELDEPLOY_APP_COMMON_H_

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "model/IModel.h"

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

struct Flag {
  std::string name;
  std::function<void()> apply;
};

struct BatchStats {
  size_t submitted = 0;
  size_t done = 0;
  double elapsed_ms = 0.0;
};

bool HelpRequested(int argc, char* argv[]);
int ParseInt(const std::string& text, const std::string& name);
float ParseThreshold(const std::string& text, const std::string& name);
CommandLine ParseArguments(int argc, char* argv[], int default_img_size,
                           std::span<const Option> options, std::span<const Flag> flags = {});
std::unique_ptr<deploy::ResultBase> RunSingle(deploy::IModel& model, const std::string& path);
BatchStats RunBatch(deploy::IModel& model, const std::vector<std::string>& paths,
                    std::vector<std::unique_ptr<deploy::ResultBase>>& results,
                    int workers = kWorkers, size_t queue_cap = kQueueCap);
void Report(const deploy::ResultBase& result);
void PrintBatch(const BatchStats& stats);
void RunModel(deploy::IModel& model, const std::vector<std::string>& image_paths);

}

#endif
