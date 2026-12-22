#include "model/YoloV8.h"

#include <algorithm>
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

std::shared_ptr<deploy::YoloV8> GetOrLoadYoloV8Fp16() {
  static const std::shared_ptr<deploy::YoloV8> model = [] {
    if (GetYoloModelPath() == nullptr) {
      return std::shared_ptr<deploy::YoloV8>{};
    }
    deploy::YoloV8Config config;
    config.engine.precision = deploy::Precision::kFP16;
    return std::make_shared<deploy::YoloV8>(GetYoloModelPath(), config);
  }();
  return model;
}

std::shared_ptr<deploy::YoloV8> GetOrLoadYoloV8GpuPreprocess() {
  static const std::shared_ptr<deploy::YoloV8> model = [] {
    if (GetYoloModelPath() == nullptr) {
      return std::shared_ptr<deploy::YoloV8>{};
    }
    deploy::YoloV8Config config;
    config.gpu_preprocess = true;
    return std::make_shared<deploy::YoloV8>(GetYoloModelPath(), config);
  }();
  return model;
}

float BoxIou(const deploy::Detection& a, const deploy::Detection& b) {
  const float inter_w = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float inter_h = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float inter = inter_w * inter_h;
  const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
  const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter <= 0.0f ? 0.0f : inter / (area_a + area_b - inter);
}

void ExpectCloseDetections(const std::vector<deploy::Detection>& expect,
                           const std::vector<deploy::Detection>& actual, float pixel_tolerance,
                           float score_tolerance) {
  ASSERT_EQ(actual.size(), expect.size());
  std::vector<bool> used(actual.size(), false);
  for (const deploy::Detection& e : expect) {
    int best = -1;
    float best_iou = 0.0f;
    for (size_t j = 0; j < actual.size(); ++j) {
      if (used[j] || actual[j].class_index != e.class_index) {
        continue;
      }
      const float v = BoxIou(e, actual[j]);
      if (v > best_iou) {
        best = static_cast<int>(j);
        best_iou = v;
      }
    }
    ASSERT_GE(best, 0) << "no match for class " << e.class_index;
    used[best] = true;
    EXPECT_GT(best_iou, 0.8f) << "class " << e.class_index;
    EXPECT_NEAR(actual[best].x1, e.x1, pixel_tolerance);
    EXPECT_NEAR(actual[best].y1, e.y1, pixel_tolerance);
    EXPECT_NEAR(actual[best].x2, e.x2, pixel_tolerance);
    EXPECT_NEAR(actual[best].y2, e.y2, pixel_tolerance);
    EXPECT_NEAR(actual[best].score, e.score, score_tolerance);
  }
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
  EXPECT_EQ(config.engine.precision, deploy::Precision::kFP32);
  EXPECT_EQ(config.engine.builder_opt_level, 3);
  EXPECT_TRUE(config.engine.engine_cache.enabled);
  EXPECT_TRUE(config.engine.engine_cache.dir.empty());
  EXPECT_TRUE(config.runtime.cuda_graph);
  EXPECT_FALSE(config.gpu_preprocess);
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
  for (int bad_precision : {-1, 2, 99}) {
    deploy::YoloV8Config config;
    config.engine.precision = static_cast<deploy::Precision>(bad_precision);
    EXPECT_THROW((deploy::YoloV8("unused.onnx", config)), std::invalid_argument);
  }
  for (int bad_level : {-1, 6, 100}) {
    deploy::YoloV8Config config;
    config.engine.builder_opt_level = bad_level;
    EXPECT_THROW((deploy::YoloV8("unused.onnx", config)), std::invalid_argument);
  }
}

TEST(YoloV8Test, EndToFp16StaysCloseToFp32Detections) {
  const std::shared_ptr<deploy::YoloV8> fp32_model = GetOrLoadYoloV8();
  const std::shared_ptr<deploy::YoloV8> fp16_model = GetOrLoadYoloV8Fp16();
  if (!fp32_model || !fp16_model) {
    GTEST_SKIP() << kSkipYoloMessage;
  }
  EXPECT_EQ(fp16_model->InputShape(), fp32_model->InputShape());
  const cv::Mat image = cv::imread(YOLO_TEST_ASSET, cv::IMREAD_COLOR);
  deploy::ImageInput input;
  input.image = {image.data,       image.cols, image.rows,
                 image.channels(), image.step, deploy::PixelFormat::kBGR8};
  input.source_id = YOLO_TEST_ASSET;

  const std::unique_ptr<deploy::ResultBase> fp32_result =
      fp32_model->RunFrame(*fp32_model->PrepareFrame(input));
  const std::unique_ptr<deploy::ResultBase> fp16_result =
      fp16_model->RunFrame(*fp16_model->PrepareFrame(input));
  const auto* fp32_typed = dynamic_cast<const deploy::YoloV8Result*>(fp32_result.get());
  const auto* fp16_typed = dynamic_cast<const deploy::YoloV8Result*>(fp16_result.get());
  ASSERT_NE(fp32_typed, nullptr);
  ASSERT_NE(fp16_typed, nullptr);
  ASSERT_EQ(fp32_typed->detections.size(), 5u);
  ASSERT_EQ(fp16_typed->detections.size(), 5u);
  EXPECT_EQ(fp16_typed->class_names.size(), 80u);
  ExpectCloseDetections(fp32_typed->detections, fp16_typed->detections, 3.0f, 0.03f);
}

TEST(YoloV8Test, GpuPreprocessMatchesTheCpuPathDetections) {
  const std::shared_ptr<deploy::YoloV8> cpu_model = GetOrLoadYoloV8();
  const std::shared_ptr<deploy::YoloV8> gpu_model = GetOrLoadYoloV8GpuPreprocess();
  if (!cpu_model || !gpu_model) {
    GTEST_SKIP() << kSkipYoloMessage;
  }
  EXPECT_EQ(gpu_model->InputShape(), cpu_model->InputShape());

  cv::Mat image = cv::imread(YOLO_TEST_ASSET, cv::IMREAD_COLOR);
  const auto make_input = [&](const cv::Mat& mat, deploy::PixelFormat format,
                              const std::string& id) {
    deploy::ImageInput input;
    input.image = {mat.data, mat.cols, mat.rows, mat.channels(), mat.step, format};
    input.source_id = id;
    return input;
  };
  const auto expect_same = [&](const std::unique_ptr<deploy::ResultBase>& cpu_result,
                               const std::unique_ptr<deploy::ResultBase>& gpu_result) {
    const auto* cpu_typed = dynamic_cast<const deploy::YoloV8Result*>(cpu_result.get());
    const auto* gpu_typed = dynamic_cast<const deploy::YoloV8Result*>(gpu_result.get());
    ASSERT_NE(cpu_typed, nullptr);
    ASSERT_NE(gpu_typed, nullptr);
    EXPECT_EQ(gpu_typed->source_id, cpu_typed->source_id);
    EXPECT_EQ(gpu_typed->note, cpu_typed->note);
    EXPECT_EQ(gpu_typed->class_names.size(), cpu_typed->class_names.size());
    ASSERT_EQ(gpu_typed->detections.size(), cpu_typed->detections.size());
    for (size_t i = 0; i < cpu_typed->detections.size(); ++i) {
      const deploy::Detection& expect = cpu_typed->detections[i];
      const deploy::Detection& actual = gpu_typed->detections[i];
      EXPECT_EQ(actual.class_index, expect.class_index);
      EXPECT_FLOAT_EQ(actual.x1, expect.x1);
      EXPECT_FLOAT_EQ(actual.y1, expect.y1);
      EXPECT_FLOAT_EQ(actual.x2, expect.x2);
      EXPECT_FLOAT_EQ(actual.y2, expect.y2);
      EXPECT_FLOAT_EQ(actual.score, expect.score);
    }
  };

  const auto run_both = [&](const deploy::ImageInput& input) {
    const std::unique_ptr<deploy::ResultBase> cpu_result =
        cpu_model->RunFrame(*cpu_model->PrepareFrame(input));
    expect_same(cpu_result, gpu_model->RunFrame(*gpu_model->PrepareFrame(input)));
  };

  std::unique_ptr<deploy::FrameBase> gpu_frame =
      gpu_model->PrepareFrame(make_input(image, deploy::PixelFormat::kBGR8, YOLO_TEST_ASSET));
  auto* typed_frame = dynamic_cast<deploy::YoloV8Frame*>(gpu_frame.get());
  ASSERT_NE(typed_frame, nullptr);
  EXPECT_TRUE(typed_frame->blob.empty());
  ASSERT_FALSE(typed_frame->image.empty());
  EXPECT_EQ(typed_frame->original_size, cv::Size(810, 1080));
  EXPECT_FLOAT_EQ(typed_frame->letterbox.gain, 640.0f / 1080.0f);
  EXPECT_EQ(typed_frame->letterbox.left, 80);
  EXPECT_EQ(typed_frame->letterbox.top, 0);
  EXPECT_NE(typed_frame->image.data, image.data);
  const cv::Mat source_before = image.clone();
  image.setTo(cv::Scalar::all(0));
  const std::unique_ptr<deploy::ResultBase> cpu_result =
      cpu_model->RunFrame(*cpu_model->PrepareFrame(
          make_input(source_before, deploy::PixelFormat::kBGR8, YOLO_TEST_ASSET)));
  const std::unique_ptr<deploy::ResultBase> gpu_result = gpu_model->RunFrame(*gpu_frame);
  expect_same(cpu_result, gpu_result);
  auto* typed_result = dynamic_cast<deploy::YoloV8Result*>(gpu_result.get());
  ASSERT_NE(typed_result, nullptr);
  EXPECT_EQ(typed_result->detections.size(), 5u);
  EXPECT_TRUE(typed_result->note.empty());

  cv::Mat rgb;
  cv::cvtColor(source_before, rgb, cv::COLOR_BGR2RGB);
  run_both(make_input(rgb, deploy::PixelFormat::kRGB8, "cam0_0001"));
  const cv::Mat small = source_before(cv::Rect(0, 0, 810, 1000));
  run_both(make_input(small, deploy::PixelFormat::kBGR8, "small"));
  run_both(make_input(cv::Mat(64, 48, CV_8UC3, cv::Scalar(200, 30, 90)), deploy::PixelFormat::kBGR8,
                      "solid"));
  EXPECT_THROW((void)gpu_model->PrepareFrame(deploy::ImageInput{}), std::invalid_argument);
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
