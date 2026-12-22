#include "deploy/ModelDeploy.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

template <class Action>
std::string CatchRuntimeError(Action&& action) {
  try {
    action();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

template <class Action>
std::string CatchInvalidArgument(Action&& action) {
  try {
    action();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return {};
}

TEST(ModelDeployTest, InferenceBeforeLoadModelThrows) {
  deploy::ModelDeploy model;
  const std::string message =
      CatchRuntimeError([&] { (void)model.Inference(std::vector<deploy::TensorView>{}); });
  EXPECT_NE(message.find("engine is not built yet"), std::string::npos);
}

TEST(ModelDeployTest, InferViewsBeforeLoadModelThrows) {
  deploy::ModelDeploy model;
  const std::string message =
      CatchRuntimeError([&] { (void)model.InferViews(std::vector<deploy::TensorView>{}); });
  EXPECT_NE(message.find("engine is not built yet"), std::string::npos);
}

TEST(ModelDeployTest, InputInfosBeforeLoadModelThrows) {
  deploy::ModelDeploy model;
  const std::string message = CatchRuntimeError([&] { (void)model.InputInfos(); });
  EXPECT_NE(message.find("engine is not built yet"), std::string::npos);
}

TEST(ModelDeployTest, OutputInfosBeforeLoadModelThrows) {
  deploy::ModelDeploy model;
  const std::string message = CatchRuntimeError([&] { (void)model.OutputInfos(); });
  EXPECT_NE(message.find("engine is not built yet"), std::string::npos);
}

TEST(ModelDeployTest, LoadModelRejectsUnsupportedPrecisionBeforeLoading) {
  deploy::ModelDeploy model;
  const std::string message = CatchInvalidArgument(
      [&] { (void)model.LoadModel("/nonexistent/x.onnx", {}, static_cast<deploy::Precision>(7)); });
  EXPECT_EQ(message, "ModelDeployImpTensorRT::LoadModel: unsupported precision 7");
}

TEST(ModelDeployTest, PrecisionToString) {
  EXPECT_EQ(deploy::ToString(deploy::Precision::kFP32), "fp32");
  EXPECT_EQ(deploy::ToString(deploy::Precision::kFP16), "fp16");
  EXPECT_EQ(deploy::ToString(static_cast<deploy::Precision>(9)), "unknown");
}

}
