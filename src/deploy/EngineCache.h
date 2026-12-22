#ifndef CVMODELDEPLOY_ENGINE_CACHE_H_
#define CVMODELDEPLOY_ENGINE_CACHE_H_

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "deploy/ModelDeploy.h"

namespace deploy {

struct EngineCacheKey {
  std::string model_stem;
  std::string onnx_hash;
  Precision precision = Precision::kFP32;
  std::vector<std::vector<int64_t>> shapes;
  std::string device;
  std::string tensorrt_version;
  int opt_level = 3;
};

std::string EngineCacheFileName(const EngineCacheKey& key);

class EngineCache {
 public:
  EngineCache(const EngineCacheOptions& options, const EngineCacheKey& key,
              const std::filesystem::path& model_dir);

  const std::vector<std::filesystem::path>& Candidates() const { return m_candidates; }

  bool Load(std::vector<std::byte>& bytes, std::filesystem::path& source) const;

  std::filesystem::path Store(const void* data, size_t size) const;

 private:
  std::vector<std::filesystem::path> m_candidates;
};

}
#endif
