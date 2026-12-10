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

TEST(ModelDeployTest, InferenceBeforeLoadModelThrows) {
  deploy::ModelDeploy model;
  const std::string message =
      CatchRuntimeError([&] { (void)model.Inference(std::vector<deploy::TensorView>{}); });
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

}
