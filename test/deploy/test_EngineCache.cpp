#include "deploy/EngineCache.h"

#include <cstdlib>
#include <fstream>

#include <unistd.h>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

deploy::EngineCacheKey MakeKey() {
  deploy::EngineCacheKey key;
  key.model_stem = "yolov8n";
  key.onnx_hash = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678deadbeefcafef00dba11cafe";
  key.precision = deploy::Precision::kFP16;
  key.shapes = {{1, 3, 640, 640}};
  key.device = "sm89.NVIDIA_GeForce_RTX_4060";
  key.tensorrt_version = "10.16.1";
  key.opt_level = 3;
  return key;
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : m_name(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      m_old = old;
      m_set = true;
    }
    Set(value);
  }
  ~ScopedEnv() { Set(m_set ? m_old.c_str() : nullptr); }

 private:
  void Set(const char* value) {
    if (value == nullptr) {
      unsetenv(m_name.c_str());
    } else {
      setenv(m_name.c_str(), value, 1);
    }
  }
  std::string m_name;
  std::string m_old;
  bool m_set = false;
};

class TempDir {
 public:
  TempDir() {
    m_path = std::filesystem::temp_directory_path() /
             ("cvmodeldeploy_engine_cache_test_" + std::to_string(getpid()));
    std::filesystem::remove_all(m_path);
    std::filesystem::create_directories(m_path);
  }
  ~TempDir() { std::filesystem::remove_all(m_path); }
  const std::filesystem::path& path() const { return m_path; }
  size_t FileCount() const {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(m_path)) {
      count += entry.is_regular_file() ? 1u : 0u;
    }
    return count;
  }

 private:
  std::filesystem::path m_path;
};

}

TEST(EngineCacheTest, FileNameEncodesEveryPartOfTheKey) {
  EXPECT_EQ(EngineCacheFileName(MakeKey()),
            "yolov8n.fp16.1x3x640x640.sm89_NVIDIA_GeForce_RTX_4060.trt10_16_1.opt3.a1b2c3d4e5f60718"
            ".engine");
  deploy::EngineCacheKey key = MakeKey();
  key.model_stem = "my model (1)";
  key.precision = deploy::Precision::kFP32;
  key.shapes = {{1, 3, 224, 224}, {1, 3, 224, 224}};
  key.tensorrt_version = "10.1";
  key.opt_level = 5;
  EXPECT_EQ(EngineCacheFileName(key),
            "my_model__1_.fp32.1x3x224x224-1x3x224x224.sm89_NVIDIA_GeForce_RTX_4060.trt10_1.opt5."
            "a1b2c3d4e5f60718.engine");
  key.onnx_hash = "short";
  EXPECT_EQ(EngineCacheFileName(key).substr(EngineCacheFileName(key).rfind('.')), ".engine");
  EXPECT_NE(EngineCacheFileName(key).find("short.engine"), std::string::npos);
  key.shapes = {};
  EXPECT_NE(EngineCacheFileName(key).find(".fp32.static."), std::string::npos);
}

TEST(EngineCacheTest, ExplicitDirIsTheOnlyCandidate) {
  deploy::EngineCacheOptions options;
  options.dir = "/tmp/engines";
  const deploy::EngineCache cache(options, MakeKey(), "/models");
  ASSERT_EQ(cache.Candidates().size(), 1u);
  EXPECT_EQ(cache.Candidates()[0],
            "/tmp/engines/"
            "yolov8n.fp16.1x3x640x640.sm89_NVIDIA_GeForce_RTX_4060.trt10_16_1.opt3."
            "a1b2c3d4e5f60718.engine");
}

TEST(EngineCacheTest, DefaultCandidatesAreModelDirThenUserCacheDir) {
  ScopedEnv cache_dir("CVMODELDEPLOY_CACHE_DIR", "/home/someone/cache");
  ScopedEnv home("HOME", "/home/someone");
  deploy::EngineCacheOptions options;
  const deploy::EngineCache cache(options, MakeKey(), "/models");
  ASSERT_EQ(cache.Candidates().size(), 2u);
  EXPECT_EQ(cache.Candidates()[0].parent_path(), "/models/.cvmodeldeploy");
  EXPECT_EQ(cache.Candidates()[1].parent_path(), "/home/someone/cache");

  ScopedEnv empty_cache_dir("CVMODELDEPLOY_CACHE_DIR", "");
  const deploy::EngineCache home_cache(options, MakeKey(), "/models");
  ASSERT_EQ(home_cache.Candidates().size(), 2u);
  EXPECT_EQ(home_cache.Candidates()[1].parent_path(), "/home/someone/.cache/cvmodeldeploy");

  ScopedEnv no_home("HOME", nullptr);
  const deploy::EngineCache no_user_cache(options, MakeKey(), "/models");
  ASSERT_EQ(no_user_cache.Candidates().size(), 1u);
}

TEST(EngineCacheTest, StoreThenLoadRoundTripsAndLeavesNoTempFiles) {
  TempDir dir;
  deploy::EngineCacheOptions options;
  options.dir = dir.path();
  const deploy::EngineCache cache(options, MakeKey(), "/models");

  std::vector<std::byte> bytes;
  std::filesystem::path source;
  EXPECT_FALSE(cache.Load(bytes, source));
  EXPECT_TRUE(source.empty());

  const std::string payload(100000, 'e');
  const std::filesystem::path stored = cache.Store(payload.data(), payload.size());
  EXPECT_EQ(stored, cache.Candidates()[0]);
  EXPECT_EQ(dir.FileCount(), 1u);

  bytes.clear();
  source.clear();
  ASSERT_TRUE(cache.Load(bytes, source));
  EXPECT_EQ(source, stored);
  ASSERT_EQ(bytes.size(), payload.size());
  EXPECT_EQ(std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()), payload);
  EXPECT_EQ(dir.FileCount(), 1u);
}

TEST(EngineCacheTest, StoreFallsBackWhenTheModelDirIsNotWritable) {
  TempDir dir;
  ScopedEnv cache_dir("CVMODELDEPLOY_CACHE_DIR", dir.path().c_str());
  deploy::EngineCacheOptions options;
  const std::filesystem::path blocked =
      std::filesystem::temp_directory_path() / "cvmodeldeploy_blocker";
  { std::ofstream(blocked) << "file"; }
  const deploy::EngineCache cache(options, MakeKey(), blocked / "sub");
  ASSERT_EQ(cache.Candidates().size(), 2u);

  const std::string payload(10, 'x');
  const std::filesystem::path stored = cache.Store(payload.data(), payload.size());
  EXPECT_EQ(stored, cache.Candidates()[1]);
  std::vector<std::byte> bytes;
  std::filesystem::path source;
  EXPECT_TRUE(cache.Load(bytes, source));
  EXPECT_EQ(source, stored);

  options.dir = blocked / "sub" / "engines";
  const deploy::EngineCache strict(options, MakeKey(), blocked / "sub");
  EXPECT_TRUE(strict.Store(payload.data(), payload.size()).empty());
  EXPECT_FALSE(strict.Load(bytes, source));
  std::filesystem::remove(blocked);
}

TEST(EngineCacheTest, LoadedFromCacheIsFalseBeforeAnyLoad) {
  deploy::ModelDeploy model;
  EXPECT_FALSE(model.LoadedFromCache());
}
