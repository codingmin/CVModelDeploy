#include "deploy/EngineCache.h"

#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <system_error>

namespace deploy {

namespace {

std::string Sanitize(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  for (char c : text) {
    out += std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '_';
  }
  return out;
}

std::string Describe(const std::vector<int64_t>& shape) {
  std::string text;
  for (int64_t dim : shape) {
    if (!text.empty()) {
      text += 'x';
    }
    text += std::to_string(dim);
  }
  return text;
}

std::string Describe(const std::vector<std::vector<int64_t>>& shapes) {
  if (shapes.empty()) {
    return "static";
  }
  std::string text;
  for (const std::vector<int64_t>& shape : shapes) {
    if (!text.empty()) {
      text += '-';
    }
    text += Describe(shape);
  }
  return text;
}

std::filesystem::path UserCacheDir() {
  if (const char* override_dir = std::getenv("CVMODELDEPLOY_CACHE_DIR");
      override_dir != nullptr && override_dir[0] != '\0') {
    return override_dir;
  }
  const char* home = std::getenv("HOME");
  if (home == nullptr) {
    return {};
  }
  return std::filesystem::path(home) / ".cache" / "cvmodeldeploy";
}

bool WriteAtomically(const std::filesystem::path& target, const void* data, size_t size) {
  std::error_code error;
  std::filesystem::create_directories(target.parent_path(), error);
  if (error && !std::filesystem::is_directory(target.parent_path())) {
    return false;
  }
  const std::filesystem::path temp =
      target.string() + ".tmp." + std::to_string(static_cast<long>(getpid()));
  {
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    if (!out) {
      return false;
    }
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    out.flush();
    if (!out) {
      std::filesystem::remove(temp, error);
      return false;
    }
  }
  std::filesystem::rename(temp, target, error);
  if (error) {
    std::filesystem::remove(temp, error);
    return false;
  }
  return true;
}

}

std::string EngineCacheFileName(const EngineCacheKey& key) {
  std::string name = Sanitize(key.model_stem) + "." + ToString(key.precision) + "." +
                     Describe(key.shapes) + "." + Sanitize(key.device) + ".trt" +
                     Sanitize(key.tensorrt_version) + ".opt" + std::to_string(key.opt_level) + "." +
                     key.onnx_hash.substr(0, std::min<size_t>(key.onnx_hash.size(), 16)) +
                     ".engine";
  return name;
}

EngineCache::EngineCache(const EngineCacheOptions& options, const EngineCacheKey& key,
                         const std::filesystem::path& model_dir) {
  const std::string file_name = EngineCacheFileName(key);
  if (!options.dir.empty()) {
    m_candidates.push_back(options.dir / file_name);
    return;
  }
  m_candidates.push_back(model_dir / ".cvmodeldeploy" / file_name);
  const std::filesystem::path user_dir = UserCacheDir();
  if (!user_dir.empty()) {
    m_candidates.push_back(user_dir / file_name);
  }
}

bool EngineCache::Load(std::vector<std::byte>& bytes, std::filesystem::path& source) const {
  for (const std::filesystem::path& candidate : m_candidates) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(candidate, error)) {
      continue;
    }
    std::ifstream in(candidate, std::ios::binary | std::ios::ate);
    if (!in) {
      continue;
    }
    const std::streamoff size = in.tellg();
    if (size <= 0) {
      continue;
    }
    bytes.resize(static_cast<size_t>(size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size)) {
      continue;
    }
    source = candidate;
    return true;
  }
  return false;
}

std::filesystem::path EngineCache::Store(const void* data, size_t size) const {
  for (const std::filesystem::path& candidate : m_candidates) {
    if (WriteAtomically(candidate, data, size)) {
      return candidate;
    }
    std::cout << "[ModelDeployImpTensorRT] engine cache: cannot write " << candidate << std::endl;
  }
  return {};
}

}
