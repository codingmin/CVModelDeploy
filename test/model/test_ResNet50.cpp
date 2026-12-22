#include "model/ResNet50.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app/AppCommon.h"
#include "model/YoloV8.h"

namespace {

const char* const kSkipResNetMessage =
    "set CVMODELDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";

std::shared_ptr<deploy::ResNet50> GetOrLoadResNet50() {
  static const std::shared_ptr<deploy::ResNet50> model = [] {
    const char* model_path = std::getenv("CVMODELDEPLOY_ONNX_MODEL");
    if (model_path == nullptr) {
      return std::shared_ptr<deploy::ResNet50>{};
    }
    return std::make_shared<deploy::ResNet50>(model_path);
  }();
  return model;
}

template <class Action>
std::string CatchRuntimeError(Action&& action) {
  try {
    action();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

TEST(ResNet50Test, ConfigAndStructsHaveExpectedDefaults) {
  const deploy::ResNet50Config config;
  EXPECT_EQ(config.img_size, deploy::ResNet50::kDefaultImgSize);
  EXPECT_EQ(config.img_size, 224);
  EXPECT_EQ(config.engine.precision, deploy::Precision::kFP32);
  EXPECT_EQ(config.engine.builder_opt_level, 3);
  EXPECT_TRUE(config.engine.engine_cache.enabled);
  EXPECT_TRUE(config.engine.engine_cache.dir.empty());
  EXPECT_TRUE(config.runtime.cuda_graph);
  EXPECT_TRUE(config.save_dir.empty());

  const deploy::ResNet50Frame frame;
  EXPECT_TRUE(frame.source_id.empty());
  EXPECT_TRUE(frame.blob.empty());
  EXPECT_TRUE(frame.image.empty());

  const deploy::ResNet50Result result;
  EXPECT_TRUE(result.source_id.empty());
  EXPECT_TRUE(result.note.empty());
  EXPECT_EQ(result.class_index, -1);
  EXPECT_TRUE(result.class_name.empty());
}

TEST(ResNet50Test, ResultFormatMatchesExpectedText) {
  deploy::ResNet50Result result;
  result.source_id = "fishOne.jpg";
  result.class_index = 392;
  result.class_name = "rock beauty, Holocanthus tricolor";
  EXPECT_EQ(result.Format(),
            "fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, "
            "Holocanthus tricolor");

  result.note = "saved: runs/cls/fishOne.jpg";
  EXPECT_EQ(result.Format(),
            "fishOne.jpg -> predicted class index: 392; predicted class name: rock beauty, "
            "Holocanthus tricolor\nsaved: runs/cls/fishOne.jpg");

  deploy::ResNet50Result anonymous;
  anonymous.class_index = 392;
  anonymous.class_name = "rock beauty, Holocanthus tricolor";
  EXPECT_EQ(anonymous.Format(),
            "predicted class index: 392; predicted class name: rock beauty, Holocanthus tricolor");
}

TEST(ResNet50Test, ConstructorRejectsNonPositiveImgSize) {
  for (int bad_size : {0, -1, -224}) {
    deploy::ResNet50Config config;
    config.img_size = bad_size;
    EXPECT_THROW((deploy::ResNet50("unused.onnx", config)), std::invalid_argument);
  }
}

TEST(ResNet50Test, ConstructorRejectsSaveDirThatIsAFile) {
  deploy::ResNet50Config config;
  config.save_dir = TEST_ASSET;
  const std::string message =
      CatchRuntimeError([&] { (void)deploy::ResNet50("unused.onnx", config); });
  EXPECT_EQ(message, std::string("save_dir is not a directory: ") + TEST_ASSET);
}

TEST(ResNet50Test, ConstructorThrowsOnMissingModelFile) {
  EXPECT_THROW((deploy::ResNet50("/nonexistent/resnet50.onnx")), std::runtime_error);
}

TEST(ResNet50Test, EndToEndPrepareFrameAndRunFrameClassifyMemoryInputs) {
  const std::shared_ptr<deploy::ResNet50> model = GetOrLoadResNet50();
  if (!model) {
    GTEST_SKIP() << kSkipResNetMessage;
  }
  EXPECT_EQ(model->InputShape(), (std::vector<int64_t>{1, 3, 224, 224}));

  const cv::Mat image = cv::imread(TEST_ASSET, cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());

  deploy::IModel& base = *model;
  deploy::ImageInput bgr_input;
  bgr_input.image = {image.data,       image.cols, image.rows,
                     image.channels(), image.step, deploy::PixelFormat::kBGR8};
  bgr_input.source_id = TEST_ASSET;

  std::unique_ptr<deploy::FrameBase> frame = base.PrepareFrame(bgr_input);
  ASSERT_NE(frame, nullptr);
  auto* typed_frame = dynamic_cast<deploy::ResNet50Frame*>(frame.get());
  ASSERT_NE(typed_frame, nullptr);
  EXPECT_EQ(typed_frame->source_id, TEST_ASSET);
  EXPECT_EQ(typed_frame->blob.size(), 3u * 224u * 224u);
  EXPECT_TRUE(typed_frame->image.empty());

  const std::unique_ptr<deploy::ResultBase> result = base.RunFrame(*frame);
  ASSERT_NE(result, nullptr);
  auto* typed_result = dynamic_cast<deploy::ResNet50Result*>(result.get());
  ASSERT_NE(typed_result, nullptr);
  EXPECT_EQ(typed_result->source_id, TEST_ASSET);
  EXPECT_EQ(typed_result->class_index, 392);
  EXPECT_FALSE(typed_result->class_name.empty());
  EXPECT_TRUE(typed_result->note.empty());
  EXPECT_NE(result->Format().find("predicted class index: 392"), std::string::npos);

  cv::Mat rgb;
  cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  deploy::ImageInput rgb_input;
  rgb_input.image = {rgb.data,       rgb.cols, rgb.rows,
                     rgb.channels(), rgb.step, deploy::PixelFormat::kRGB8};
  rgb_input.source_id = "cam0_0001";
  std::unique_ptr<deploy::FrameBase> rgb_frame = base.PrepareFrame(rgb_input);
  const std::unique_ptr<deploy::ResultBase> rgb_result = base.RunFrame(*rgb_frame);
  auto* typed_rgb = dynamic_cast<deploy::ResNet50Result*>(rgb_result.get());
  ASSERT_NE(typed_rgb, nullptr);
  EXPECT_EQ(typed_rgb->source_id, "cam0_0001");
  EXPECT_EQ(typed_rgb->class_index, 392);

  const size_t row_bytes = static_cast<size_t>(image.cols) * 3u;
  const size_t padded_step = row_bytes + 16u;
  std::vector<uint8_t> padded(static_cast<size_t>(image.rows) * padded_step, 0);
  for (int r = 0; r < image.rows; ++r) {
    std::memcpy(padded.data() + static_cast<size_t>(r) * padded_step, image.ptr(r), row_bytes);
  }
  deploy::ImageInput padded_input;
  padded_input.image = {
      padded.data(), image.cols, image.rows, 3, padded_step, deploy::PixelFormat::kBGR8};
  std::unique_ptr<deploy::FrameBase> padded_frame = base.PrepareFrame(padded_input);
  const std::unique_ptr<deploy::ResultBase> padded_result = base.RunFrame(*padded_frame);
  auto* typed_padded = dynamic_cast<deploy::ResNet50Result*>(padded_result.get());
  ASSERT_NE(typed_padded, nullptr);
  EXPECT_TRUE(typed_padded->source_id.empty());
  EXPECT_EQ(typed_padded->class_index, 392);
  EXPECT_EQ(padded_result->Format().rfind("predicted class index: 392", 0), 0u);

  const deploy::ImageInput invalid_input;
  EXPECT_THROW((void)base.PrepareFrame(invalid_input), std::invalid_argument);
}

TEST(ResNet50Test, RunFrameRejectsWrongFrameType) {
  const std::shared_ptr<deploy::ResNet50> model = GetOrLoadResNet50();
  if (!model) {
    GTEST_SKIP() << kSkipResNetMessage;
  }
  deploy::YoloV8Frame wrong_frame;
  wrong_frame.source_id = TEST_ASSET;
  EXPECT_THROW((void)model->RunFrame(wrong_frame), std::invalid_argument);
}

TEST(ResNet50Test, RunBatchThroughIModelSkipsMissingImage) {
  const std::shared_ptr<deploy::ResNet50> model = GetOrLoadResNet50();
  if (!model) {
    GTEST_SKIP() << kSkipResNetMessage;
  }
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  const app::BatchStats stats =
      app::RunBatch(*model, {TEST_ASSET, "/nonexistent/x.jpg", TEST_ASSET}, results);
  EXPECT_EQ(stats.submitted, 3u);
  EXPECT_EQ(stats.done, 2u);
  ASSERT_EQ(results.size(), 2u);
  for (const std::unique_ptr<deploy::ResultBase>& item : results) {
    auto* typed = dynamic_cast<deploy::ResNet50Result*>(item.get());
    ASSERT_NE(typed, nullptr);
    EXPECT_EQ(typed->class_index, 392);
  }
}

}
