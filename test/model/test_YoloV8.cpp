#include "model/YoloV8.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app/AppCommon.h"
#include "model/ResNet50.h"

namespace {

const char* const kSkipYoloMessage =
    "set CVMODELDEPLOY_YOLO_ONNX=/path/to/yolov8n.onnx to enable this GPU test";

class TempDir {
 public:
  explicit TempDir(const std::string& name)
      : m_path(std::filesystem::temp_directory_path() / "cvmodeldeploy_tests" / name) {
    std::filesystem::remove_all(m_path);
    std::filesystem::create_directories(m_path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(m_path, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;

  const std::filesystem::path& path() const { return m_path; }

 private:
  std::filesystem::path m_path;
};

std::string ReadAll(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

std::shared_ptr<deploy::YoloV8> GetOrLoadYoloV8() {
  static const std::shared_ptr<deploy::YoloV8> model = [] {
    const char* model_path = std::getenv("CVMODELDEPLOY_YOLO_ONNX");
    if (model_path == nullptr) {
      return std::shared_ptr<deploy::YoloV8>{};
    }
    return std::make_shared<deploy::YoloV8>(model_path);
  }();
  return model;
}

const char* GetYoloModelPath() {
  return std::getenv("CVMODELDEPLOY_YOLO_ONNX");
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

TEST(YoloV8Test, ConfigAndStructsHaveExpectedDefaults) {
  const deploy::YoloV8Config config;
  EXPECT_EQ(config.img_size, deploy::YoloV8::kDefaultImgSize);
  EXPECT_EQ(config.img_size, 640);
  EXPECT_FLOAT_EQ(config.conf, deploy::YoloV8::kDefaultConf);
  EXPECT_FLOAT_EQ(config.iou, deploy::YoloV8::kDefaultIou);
  EXPECT_EQ(config.max_det, deploy::YoloV8::kDefaultMaxDet);
  EXPECT_TRUE(config.save_dir.empty());
  EXPECT_TRUE(config.save_txt_dir.empty());

  const deploy::YoloV8Frame frame;
  EXPECT_TRUE(frame.source_id.empty());
  EXPECT_TRUE(frame.blob.empty());
  EXPECT_TRUE(frame.image.empty());

  const deploy::YoloV8Result result;
  EXPECT_TRUE(result.source_id.empty());
  EXPECT_TRUE(result.note.empty());
  EXPECT_TRUE(result.detections.empty());
  EXPECT_TRUE(result.class_names.empty());
}

TEST(YoloV8Test, ResultFormatHandlesZeroOneAndManyDetections) {
  deploy::YoloV8Result empty;
  empty.source_id = "empty.jpg";
  EXPECT_EQ(empty.Format(), "empty.jpg -> 0 objects");

  deploy::YoloV8Result single;
  single.source_id = "bus.jpg";
  single.class_names = {"person", "bus"};
  single.detections.push_back({10.6f, 20.6f, 30.6f, 40.8f, 0.85f, 1});
  EXPECT_EQ(single.Format(), "bus.jpg -> 1 object\n  bus 0.85 [11, 21, 31, 41]");

  single.note = "saved: runs/yolo/bus.jpg";
  EXPECT_EQ(single.Format(),
            "bus.jpg -> 1 object\n  bus 0.85 [11, 21, 31, 41]\nsaved: runs/yolo/bus.jpg");

  deploy::YoloV8Result multiple;
  multiple.source_id = "scene.jpg";
  multiple.detections.push_back({1.0f, 2.0f, 3.0f, 4.0f, 0.5f, 0});
  multiple.detections.push_back({5.0f, 6.0f, 7.0f, 8.0f, 0.4f, 2});
  EXPECT_EQ(multiple.Format(),
            "scene.jpg -> 2 objects\n  class 0 0.50 [1, 2, 3, 4]\n  class 2 0.40 [5, 6, 7, 8]");

  deploy::YoloV8Result anonymous;
  EXPECT_EQ(anonymous.Format(), "0 objects");
}

TEST(YoloV8Test, ConstructorRejectsInvalidConfigValues) {
  for (int bad_size : {0, -1}) {
    deploy::YoloV8Config config;
    config.img_size = bad_size;
    EXPECT_THROW((deploy::YoloV8("unused.onnx", config)), std::invalid_argument);
  }
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (float bad_conf : {-0.1f, 1.1f, nan}) {
    deploy::YoloV8Config config;
    config.conf = bad_conf;
    EXPECT_THROW((deploy::YoloV8("unused.onnx", config)), std::invalid_argument);
  }
  for (float bad_iou : {-0.1f, 1.1f, nan}) {
    deploy::YoloV8Config config;
    config.iou = bad_iou;
    EXPECT_THROW((deploy::YoloV8("unused.onnx", config)), std::invalid_argument);
  }
  for (int bad_max_det : {0, -5}) {
    deploy::YoloV8Config config;
    config.max_det = bad_max_det;
    EXPECT_THROW((deploy::YoloV8("unused.onnx", config)), std::invalid_argument);
  }
}

TEST(YoloV8Test, ConstructorRejectsSaveDirThatIsAFile) {
  deploy::YoloV8Config config;
  config.save_dir = YOLO_TEST_ASSET;
  const std::string message =
      CatchRuntimeError([&] { (void)deploy::YoloV8("unused.onnx", config); });
  EXPECT_EQ(message, std::string("save_dir is not a directory: ") + YOLO_TEST_ASSET);
}

TEST(YoloV8Test, ConstructorRejectsSaveTxtDirThatIsAFile) {
  deploy::YoloV8Config config;
  config.save_txt_dir = YOLO_TEST_ASSET;
  const std::string message =
      CatchRuntimeError([&] { (void)deploy::YoloV8("unused.onnx", config); });
  EXPECT_EQ(message, std::string("save_txt_dir is not a directory: ") + YOLO_TEST_ASSET);
}

TEST(YoloV8Test, EndToEndSaveTxtWritesOneLabelFileAndKeepsIt) {
  const char* model_path = GetYoloModelPath();
  if (model_path == nullptr) {
    GTEST_SKIP() << kSkipYoloMessage;
  }
  TempDir dir("yolo_save_txt");
  deploy::YoloV8Config config;
  config.save_txt_dir = dir.path();
  deploy::YoloV8 model(model_path, config);
  ASSERT_TRUE(std::filesystem::exists(dir.path()));

  const std::unique_ptr<deploy::ResultBase> result = app::RunSingle(model, YOLO_TEST_ASSET);
  auto* typed = dynamic_cast<deploy::YoloV8Result*>(result.get());
  ASSERT_NE(typed, nullptr);
  const std::filesystem::path target = dir.path() / "bus.txt";
  EXPECT_EQ(typed->note, "saved: " + target.string());
  EXPECT_EQ(ReadAll(target),
            deploy::YoloDetect::ToLabelFile(typed->detections, cv::Size(810, 1080)));
  EXPECT_EQ(typed->detections.size(), 5u);

  const std::unique_ptr<deploy::ResultBase> again = app::RunSingle(model, YOLO_TEST_ASSET);
  EXPECT_NE(again->Format().find("warn: already exists, not overwritten: " + target.string()),
            std::string::npos);
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(dir.path()),
                          std::filesystem::directory_iterator{}),
            1);
}

TEST(YoloV8Test, ConstructorThrowsOnMissingModelFile) {
  EXPECT_THROW((deploy::YoloV8("/nonexistent/yolov8n.onnx")), std::runtime_error);
}

TEST(YoloV8Test, EndToEndPrepareFrameAndRunFrameDetectMemoryInputs) {
  const std::shared_ptr<deploy::YoloV8> model = GetOrLoadYoloV8();
  if (!model) {
    GTEST_SKIP() << kSkipYoloMessage;
  }
  EXPECT_EQ(model->InputShape(), (std::vector<int64_t>{1, 3, 640, 640}));
  EXPECT_EQ(model->ClassNames().size(), 80u);

  const cv::Mat image = cv::imread(YOLO_TEST_ASSET, cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());

  deploy::IModel& base = *model;
  deploy::ImageInput bgr_input;
  bgr_input.image = {image.data,       image.cols, image.rows,
                     image.channels(), image.step, deploy::PixelFormat::kBGR8};
  bgr_input.source_id = YOLO_TEST_ASSET;

  std::unique_ptr<deploy::FrameBase> frame = base.PrepareFrame(bgr_input);
  ASSERT_NE(frame, nullptr);
  auto* typed_frame = dynamic_cast<deploy::YoloV8Frame*>(frame.get());
  ASSERT_NE(typed_frame, nullptr);
  EXPECT_EQ(typed_frame->source_id, YOLO_TEST_ASSET);
  EXPECT_EQ(typed_frame->blob.size(), 3u * 640u * 640u);
  EXPECT_EQ(typed_frame->original_size, cv::Size(810, 1080));
  EXPECT_TRUE(typed_frame->image.empty());

  const std::unique_ptr<deploy::ResultBase> result = base.RunFrame(*frame);
  ASSERT_NE(result, nullptr);
  auto* typed_result = dynamic_cast<deploy::YoloV8Result*>(result.get());
  ASSERT_NE(typed_result, nullptr);
  EXPECT_EQ(typed_result->source_id, YOLO_TEST_ASSET);
  EXPECT_EQ(typed_result->detections.size(), 5u);
  EXPECT_EQ(typed_result->class_names.size(), 80u);
  EXPECT_TRUE(typed_result->note.empty());
  EXPECT_NE(result->Format().find(" -> 5 objects"), std::string::npos);

  cv::Mat rgb;
  cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  deploy::ImageInput rgb_input;
  rgb_input.image = {rgb.data,       rgb.cols, rgb.rows,
                     rgb.channels(), rgb.step, deploy::PixelFormat::kRGB8};
  rgb_input.source_id = "cam0_0001";
  std::unique_ptr<deploy::FrameBase> rgb_frame = base.PrepareFrame(rgb_input);
  const std::unique_ptr<deploy::ResultBase> rgb_result = base.RunFrame(*rgb_frame);
  auto* typed_rgb = dynamic_cast<deploy::YoloV8Result*>(rgb_result.get());
  ASSERT_NE(typed_rgb, nullptr);
  EXPECT_EQ(typed_rgb->source_id, "cam0_0001");
  EXPECT_EQ(typed_rgb->detections.size(), 5u);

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
  auto* typed_padded = dynamic_cast<deploy::YoloV8Result*>(padded_result.get());
  ASSERT_NE(typed_padded, nullptr);
  EXPECT_TRUE(typed_padded->source_id.empty());
  EXPECT_EQ(typed_padded->detections.size(), 5u);
  EXPECT_EQ(padded_result->Format().rfind("5 objects", 0), 0u);

  const deploy::ImageInput invalid_input;
  EXPECT_THROW((void)base.PrepareFrame(invalid_input), std::invalid_argument);
}

TEST(YoloV8Test, RunFrameRejectsWrongFrameType) {
  const std::shared_ptr<deploy::YoloV8> model = GetOrLoadYoloV8();
  if (!model) {
    GTEST_SKIP() << kSkipYoloMessage;
  }
  deploy::ResNet50Frame wrong_frame;
  wrong_frame.source_id = YOLO_TEST_ASSET;
  EXPECT_THROW((void)model->RunFrame(wrong_frame), std::invalid_argument);
}

TEST(YoloV8Test, RunBatchThroughIModelSkipsMissingImage) {
  const std::shared_ptr<deploy::YoloV8> model = GetOrLoadYoloV8();
  if (!model) {
    GTEST_SKIP() << kSkipYoloMessage;
  }
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  const app::BatchStats stats =
      app::RunBatch(*model, {YOLO_TEST_ASSET, "/nonexistent/x.jpg", YOLO_TEST_ASSET}, results);
  EXPECT_EQ(stats.submitted, 3u);
  EXPECT_EQ(stats.done, 2u);
  ASSERT_EQ(results.size(), 2u);
  for (const std::unique_ptr<deploy::ResultBase>& item : results) {
    auto* typed = dynamic_cast<deploy::YoloV8Result*>(item.get());
    ASSERT_NE(typed, nullptr);
    EXPECT_EQ(typed->detections.size(), 5u);
  }
}

}
