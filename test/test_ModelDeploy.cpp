#include "deploy/ModelDeploy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/CommonDefine.h"
#include "deploy/ModelDeployImpBase.h"

namespace {

class MockImp : public deploy::ModelDeployImpBase {
 public:
  std::atomic<int> init_count{0};
  std::atomic<int> load_count{0};
  std::atomic<int> inference_count{0};
  std::atomic<int> concurrent{0};
  std::atomic<int> max_concurrent{0};
  int throw_at = -1;

  void Init(const deploy::DeploySettings&) override { ++init_count; }

  void LoadModel(const std::string&) override { ++load_count; }

  std::vector<float> Inference(const std::vector<float>& input) override {
    const int c = concurrent.fetch_add(1) + 1;
    int prev = max_concurrent.load();
    while (c > prev && !max_concurrent.compare_exchange_weak(prev, c)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    concurrent.fetch_sub(1);
    const int id = inference_count.fetch_add(1) + 1;
    if (id == throw_at) {
      throw std::runtime_error("enqueueV3 failed");
    }
    return input;
  }
};

struct MockDeploy {
  std::unique_ptr<MockImp> owner = std::make_unique<MockImp>();
  MockImp& mock = *owner;
  deploy::ModelDeploy model{std::move(owner)};

  MockDeploy() = default;
  ~MockDeploy() = default;
  MockDeploy(const MockDeploy&) = delete;
  MockDeploy& operator=(const MockDeploy&) = delete;
  MockDeploy(MockDeploy&&) = delete;
  MockDeploy& operator=(MockDeploy&&) = delete;
};

std::vector<std::string> MakePaths(int n_good, int n_bad = 0) {
  std::vector<std::string> paths;
  for (int i = 0; i < n_good; ++i) {
    paths.push_back(TEST_ASSET);
  }
  for (int i = 0; i < n_bad; ++i) {
    paths.push_back("/nonexistent/no_such.jpg");
  }
  return paths;
}

class CaptureCout {
 public:
  explicit CaptureCout(std::ostream& target) : m_old(std::cout.rdbuf(target.rdbuf())) {}

  ~CaptureCout() { std::cout.rdbuf(m_old); }

  CaptureCout(const CaptureCout&) = delete;
  CaptureCout& operator=(const CaptureCout&) = delete;
  CaptureCout(CaptureCout&&) = delete;
  CaptureCout& operator=(CaptureCout&&) = delete;

 private:
  std::streambuf* m_old;
};

TEST(ModelDeployTest, DefaultSettingsAreGpuTensorrtDeviceZero) {
  const deploy::DeploySettings settings;
  EXPECT_EQ(settings.platform, deploy::Platform::kGpu);
  EXPECT_EQ(settings.framework, deploy::Framework::kTensorRT);
  EXPECT_EQ(settings.device_id, 0);
}

TEST(ModelDeployTest, CallsBeforeInitThrow) {
  deploy::ModelDeploy model;
  EXPECT_THROW(model.LoadModel("x.onnx"), std::logic_error);
  EXPECT_THROW(model.Inference({}), std::logic_error);
  EXPECT_THROW(model.RunBatchInference({}), std::logic_error);
}

TEST(ModelDeployTest, InitTwiceThrows) {
  MockDeploy d;
  EXPECT_THROW(d.model.Init(deploy::DeploySettings{}), std::logic_error);
  EXPECT_EQ(d.mock.init_count.load(), 0);
}

TEST(ModelDeployTest, InitRejectsCpuPlatform) {
  deploy::ModelDeploy model;
  deploy::DeploySettings settings;
  settings.platform = deploy::Platform::kCpu;
  std::exception_ptr error;
  try {
    model.Init(settings);
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("ModelDeployImpTensorRT::Init"), std::string::npos);
    error = std::current_exception();
  } catch (...) {
    FAIL() << "Init should throw std::invalid_argument on CPU platform";
  }
  EXPECT_TRUE(error != nullptr);
  EXPECT_THROW(model.LoadModel("x.onnx"), std::logic_error);
  EXPECT_THROW(model.Inference({}), std::logic_error);
  EXPECT_THROW(model.RunBatchInference({}), std::logic_error);
}

TEST(ModelDeployTest, InitRejectsUnknownFramework) {
  deploy::ModelDeploy model;
  deploy::DeploySettings settings;
  settings.framework = static_cast<deploy::Framework>(99);
  EXPECT_THROW(model.Init(settings), std::invalid_argument);
  EXPECT_THROW(model.LoadModel("x.onnx"), std::logic_error);
}

TEST(ModelDeployTest, InjectedImplementationReceivesCalls) {
  MockDeploy d;
  d.model.LoadModel("x.onnx");
  const std::vector<float> blob(4, 1.5f);
  const std::vector<float> out = d.model.Inference(blob);
  EXPECT_EQ(d.mock.load_count.load(), 1);
  EXPECT_EQ(d.mock.inference_count.load(), 1);
  EXPECT_EQ(out, blob);
}

TEST(ModelDeployTest, AllGoodFramesProcessed) {
  MockDeploy d;
  const auto paths = MakePaths(8);
  std::atomic<int> result_cb{0};

  deploy::PipelineOptions opt;
  opt.workers = 4;
  opt.on_result = [&](const std::vector<float>&) { ++result_cb; };

  d.model.RunBatchInference(paths, opt);

  EXPECT_EQ(result_cb.load(), 8);
  EXPECT_EQ(d.mock.inference_count.load(), 8);
}

TEST(ModelDeployTest, DecodeFailureDoesNotBreakPipeline) {
  MockDeploy d;
  const auto paths = MakePaths(6, 3);
  std::atomic<int> result_cb{0};

  deploy::PipelineOptions opt;
  opt.workers = 1;
  opt.on_result = [&](const std::vector<float>&) { ++result_cb; };

  std::ostringstream captured;
  CaptureCout capture(captured);
  d.model.RunBatchInference(paths, opt);

  EXPECT_EQ(result_cb.load(), 6);
  EXPECT_EQ(d.mock.inference_count.load(), 6);
  const std::string out = captured.str();
  EXPECT_NE(out.find("warn"), std::string::npos);
  EXPECT_EQ(std::count(out.begin(), out.end(), '\n'), 3);
}

TEST(ModelDeployTest, InferenceRunsOnSingleThread) {
  MockDeploy d;
  const auto paths = MakePaths(8);

  d.model.RunBatchInference(paths, {});

  EXPECT_EQ(d.mock.inference_count.load(), 8);
  EXPECT_EQ(d.mock.max_concurrent.load(), 1);
}

TEST(ModelDeployTest, EmptyPathListReturnsImmediately) {
  MockDeploy d;
  d.model.RunBatchInference({}, {});
  EXPECT_EQ(d.mock.inference_count.load(), 0);
}

TEST(ModelDeployTest, AllBadPathsZeroInference) {
  MockDeploy d;
  const auto paths = MakePaths(0, 4);
  std::atomic<int> result_cb{0};
  deploy::PipelineOptions opt;
  opt.on_result = [&](const std::vector<float>&) { ++result_cb; };

  d.model.RunBatchInference(paths, opt);

  EXPECT_EQ(result_cb.load(), 0);
  EXPECT_EQ(d.mock.inference_count.load(), 0);
}

TEST(ModelDeployTest, ResultCallbackReceivesInferenceOutput) {
  MockDeploy d;
  const auto paths = MakePaths(2);
  std::atomic<bool> echo_ok{true};
  std::vector<float> expect_blob;

  deploy::PipelineOptions opt;
  opt.workers = 2;
  opt.on_result = [&](const std::vector<float>& result) {
    if (expect_blob.empty()) {
      expect_blob = result;
    } else if (result != expect_blob) {
      echo_ok = false;
    }
  };
  d.model.RunBatchInference(paths, opt);

  EXPECT_TRUE(echo_ok.load());
  EXPECT_EQ(expect_blob.size(), kChannelNum * kTargetH * kTargetW);
}

TEST(ModelDeployTest, InferenceFailureSurfacesAndReturns) {
  MockDeploy d;
  d.mock.throw_at = 3;
  const auto paths = MakePaths(16);
  std::atomic<int> result_cb{0};

  deploy::PipelineOptions opt;
  opt.workers = 4;
  opt.on_result = [&](const std::vector<float>&) { ++result_cb; };

  EXPECT_THROW(d.model.RunBatchInference(paths, opt), std::runtime_error);
  EXPECT_EQ(result_cb.load(), 2);
  EXPECT_EQ(d.mock.inference_count.load(), 3);
}

TEST(ModelDeployTest, ResultCallbackFailureSurfacesAndReturns) {
  MockDeploy d;
  const auto paths = MakePaths(8);
  std::atomic<int> callback_calls{0};

  deploy::PipelineOptions opt;
  opt.workers = 2;
  opt.on_result = [&](const std::vector<float>&) {
    if (++callback_calls == 2) {
      throw std::runtime_error("callback failed");
    }
  };

  EXPECT_THROW(d.model.RunBatchInference(paths, opt), std::runtime_error);
  EXPECT_EQ(d.mock.inference_count.load(), 2);
}

}
