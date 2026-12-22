#include "postprocess/YoloDetect.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

#include "common/CocoLabels.h"
#include "deploy/ModelDeploy.h"
#include "preprocess/Letterbox.h"

namespace {

constexpr float kConf = 0.25f;
constexpr float kIou = 0.7f;
constexpr int kMaxDet = 300;
const deploy::LetterboxInfo kIdentity{};
const cv::Size kImageSize(640, 640);
const char* const kSkipMessage =
    "set CVMODELDEPLOY_YOLO_ONNX=/path/to/yolov8n.onnx to enable this GPU test";

std::vector<float> MakeOutput(int num_classes, int num_anchors) {
  return std::vector<float>((static_cast<size_t>(num_classes) + 4) * num_anchors, 0.0f);
}

void Set(std::vector<float>& output, int num_anchors, int row, int anchor, float value) {
  output[static_cast<size_t>(row) * num_anchors + anchor] = value;
}

void AddObject(std::vector<float>& output, int num_anchors, int anchor,
               const std::vector<float>& scores, float x1, float y1, float x2, float y2) {
  Set(output, num_anchors, 0, anchor, (x1 + x2) / 2);
  Set(output, num_anchors, 1, anchor, (y1 + y2) / 2);
  Set(output, num_anchors, 2, anchor, x2 - x1);
  Set(output, num_anchors, 3, anchor, y2 - y1);
  int class_index = 0;
  for (const float score : scores) {
    Set(output, num_anchors, 4 + class_index, anchor, score);
    ++class_index;
  }
}

std::vector<deploy::Detection> Decode(const std::vector<float>& output, int num_classes,
                                      float conf = kConf, float iou = kIou, int max_det = kMaxDet) {
  const int num_anchors = static_cast<int>(output.size() / (static_cast<size_t>(num_classes) + 4));
  return deploy::YoloDetect::Decode(output, num_classes, num_anchors, kIdentity, kImageSize, conf,
                                    iou, max_det);
}

TEST(YoloDetectTest, DecodePicksTheBestClassOfEachAnchor) {
  std::vector<float> output = MakeOutput(2, 3);
  AddObject(output, 3, 0, {0.3f, 0.8f}, 90, 90, 110, 110);
  AddObject(output, 3, 1, {0.1f, 0.2f}, 200, 200, 260, 260);
  const std::vector<deploy::Detection> detections = Decode(output, 2);
  ASSERT_EQ(detections.size(), 1u);
  EXPECT_FLOAT_EQ(detections[0].score, 0.8f);
  EXPECT_EQ(detections[0].class_index, 1);
  EXPECT_FLOAT_EQ(detections[0].x1, 90.0f);
  EXPECT_FLOAT_EQ(detections[0].y1, 90.0f);
  EXPECT_FLOAT_EQ(detections[0].x2, 110.0f);
  EXPECT_FLOAT_EQ(detections[0].y2, 110.0f);
}

TEST(YoloDetectTest, DecodeUsesAStrictConfidenceThreshold) {
  std::vector<float> output = MakeOutput(1, 3);
  AddObject(output, 3, 0, {0.25f}, 0, 0, 100, 100);
  AddObject(output, 3, 1, {0.26f}, 200, 0, 300, 100);
  AddObject(output, 3, 2, {0.24f}, 400, 0, 500, 100);
  const std::vector<deploy::Detection> detections = Decode(output, 1);
  ASSERT_EQ(detections.size(), 1u);
  EXPECT_FLOAT_EQ(detections[0].x1, 200.0f);
  EXPECT_FLOAT_EQ(detections[0].score, 0.26f);
}

TEST(YoloDetectTest, DecodeReturnsNothingWhenNoScorePasses) {
  EXPECT_TRUE(Decode(MakeOutput(80, 8400), 80).empty());
}

TEST(YoloDetectTest, DecodeSuppressesSameClassBoxesAboveTheIouThreshold) {
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.9f}, 0, 0, 100, 100);
  AddObject(output, 2, 1, {0.8f}, 20, 0, 120, 100);
  EXPECT_EQ(Decode(output, 1, kConf, 0.6f).size(), 1u);
  const std::vector<deploy::Detection> kept = Decode(output, 1, kConf, 0.7f);
  ASSERT_EQ(kept.size(), 2u);
  EXPECT_FLOAT_EQ(kept[0].score, 0.9f);
  EXPECT_FLOAT_EQ(kept[1].score, 0.8f);
}

TEST(YoloDetectTest, DecodeKeepsBoxesExactlyAtTheIouThreshold) {
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.9f}, 0, 0, 100, 100);
  AddObject(output, 2, 1, {0.8f}, 60, 0, 160, 100);
  EXPECT_EQ(Decode(output, 1, kConf, 0.25f).size(), 2u);
  EXPECT_EQ(Decode(output, 1, kConf, 0.2f).size(), 1u);
}

TEST(YoloDetectTest, DecodeKeepsTheSameBoxForAnotherClass) {
  std::vector<float> output = MakeOutput(2, 2);
  AddObject(output, 2, 0, {0.9f, 0.0f}, 0, 0, 100, 100);
  AddObject(output, 2, 1, {0.0f, 0.8f}, 0, 0, 100, 100);
  const std::vector<deploy::Detection> detections = Decode(output, 2);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_EQ(detections[0].class_index, 0);
  EXPECT_EQ(detections[1].class_index, 1);
}

TEST(YoloDetectTest, DecodeKeepsBoxesDisjointInBothAxes) {
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.9f}, 0, 0, 100, 100);
  AddObject(output, 2, 1, {0.8f}, 200, 200, 300, 300);
  EXPECT_EQ(Decode(output, 1, kConf, 0.1f).size(), 2u);
}

TEST(YoloDetectTest, DecodeKeepsTheHigherScoreWhateverTheAnchorOrder) {
  for (int reversed = 0; reversed < 2; ++reversed) {
    std::vector<float> output = MakeOutput(1, 2);
    if (reversed == 0) {
      AddObject(output, 2, 0, {0.5f}, 0, 0, 100, 100);
      AddObject(output, 2, 1, {0.9f}, 10, 0, 110, 100);
    } else {
      AddObject(output, 2, 0, {0.9f}, 10, 0, 110, 100);
      AddObject(output, 2, 1, {0.5f}, 0, 0, 100, 100);
    }
    const std::vector<deploy::Detection> detections = Decode(output, 1);
    ASSERT_EQ(detections.size(), 1u) << "reversed = " << reversed;
    EXPECT_FLOAT_EQ(detections[0].score, 0.9f) << "reversed = " << reversed;
    EXPECT_FLOAT_EQ(detections[0].x1, 10.0f) << "reversed = " << reversed;
  }
}

TEST(YoloDetectTest, DecodeSortsTheKeptBoxesByScore) {
  std::vector<float> output = MakeOutput(1, 3);
  AddObject(output, 3, 0, {0.5f}, 0, 0, 100, 100);
  AddObject(output, 3, 1, {0.9f}, 200, 0, 300, 100);
  AddObject(output, 3, 2, {0.7f}, 400, 0, 500, 100);
  const std::vector<deploy::Detection> detections = Decode(output, 1);
  ASSERT_EQ(detections.size(), 3u);
  EXPECT_FLOAT_EQ(detections[0].score, 0.9f);
  EXPECT_FLOAT_EQ(detections[0].x1, 200.0f);
  EXPECT_FLOAT_EQ(detections[1].score, 0.7f);
  EXPECT_FLOAT_EQ(detections[2].score, 0.5f);
}

TEST(YoloDetectTest, DecodeDoesNotSuppressAgainstASuppressedBox) {
  std::vector<float> output = MakeOutput(1, 3);
  AddObject(output, 3, 0, {0.9f}, 0, 0, 100, 100);
  AddObject(output, 3, 1, {0.8f}, 50, 0, 150, 100);
  AddObject(output, 3, 2, {0.7f}, 100, 0, 200, 100);
  const std::vector<deploy::Detection> detections = Decode(output, 1, kConf, 0.3f);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_FLOAT_EQ(detections[0].x1, 0.0f);
  EXPECT_FLOAT_EQ(detections[1].x1, 100.0f);
}

TEST(YoloDetectTest, DecodeStopsAtMaxDet) {
  std::vector<float> output = MakeOutput(1, 5);
  for (int anchor = 0; anchor < 5; ++anchor) {
    AddObject(output, 5, anchor, {0.9f - 0.1f * anchor}, 120.0f * anchor, 0, 120.0f * anchor + 100,
              100);
  }
  const std::vector<deploy::Detection> detections = Decode(output, 1, kConf, kIou, 2);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_FLOAT_EQ(detections[0].score, 0.9f);
  EXPECT_FLOAT_EQ(detections[1].score, 0.8f);
}

TEST(YoloDetectTest, DecodeKeepsOnlyTheBestMaxNmsCandidates) {
  constexpr int kAnchors = deploy::YoloDetect::kMaxNms + 1;
  std::vector<float> output = MakeOutput(2, kAnchors);
  for (int anchor = 0; anchor < kAnchors; ++anchor) {
    const float score = anchor == kAnchors - 1 ? 0.5f : 0.9f;
    const float x = static_cast<float>(2 * (anchor % 320));
    const float y = static_cast<float>(2 * (anchor / 320));
    const float class_0 = anchor % 2 == 0 ? score : 0.0f;
    const float class_1 = anchor % 2 == 1 ? score : 0.0f;
    AddObject(output, kAnchors, anchor, {class_0, class_1}, x, y, x + 1, y + 1);
  }
  const std::vector<deploy::Detection> detections = Decode(output, 2, kConf, kIou, kAnchors);
  ASSERT_EQ(detections.size(), static_cast<size_t>(deploy::YoloDetect::kMaxNms));
  EXPECT_FLOAT_EQ(detections.back().score, 0.9f);
}

TEST(YoloDetectTest, DecodeBreaksAScoreTieByClassThenAnchorOrder) {
  std::vector<float> output = MakeOutput(2, 2);
  AddObject(output, 2, 0, {0.6f, 0.6f}, 200, 0, 300, 100);
  AddObject(output, 2, 1, {0.6f, 0.5f}, 0, 0, 100, 100);
  const std::vector<deploy::Detection> detections = Decode(output, 2);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_EQ(detections[0].class_index, 0);
  EXPECT_FLOAT_EQ(detections[0].x1, 200.0f);
  EXPECT_FLOAT_EQ(detections[1].x1, 0.0f);
}

TEST(YoloDetectTest, DecodeFindsTheBestClassAmongManyRowsAndTiesToTheLowest) {
  std::vector<float> output = MakeOutput(80, 8400);
  std::vector<float> tied(80, 0.0f);
  tied[3] = 0.4f;
  tied[5] = 0.4f;
  tied[7] = 0.4f;
  AddObject(output, 8400, 0, tied, 10, 10, 50, 50);
  std::vector<float> late(80, 0.0f);
  late[0] = 0.3f;
  late[79] = 0.9f;
  AddObject(output, 8400, 8399, late, 100, 100, 200, 200);
  std::vector<float> first(80, 0.0f);
  first[0] = 0.3f;
  first[40] = 0.2f;
  AddObject(output, 8400, 4000, first, 300, 300, 400, 400);
  const std::vector<deploy::Detection> detections = Decode(output, 80);
  ASSERT_EQ(detections.size(), 3u);
  EXPECT_EQ(detections[0].class_index, 79);
  EXPECT_FLOAT_EQ(detections[0].score, 0.9f);
  EXPECT_FLOAT_EQ(detections[0].x1, 100.0f);
  EXPECT_EQ(detections[1].class_index, 3);
  EXPECT_FLOAT_EQ(detections[1].score, 0.4f);
  EXPECT_FLOAT_EQ(detections[1].x1, 10.0f);
  EXPECT_EQ(detections[2].class_index, 0);
  EXPECT_FLOAT_EQ(detections[2].score, 0.3f);
  EXPECT_FLOAT_EQ(detections[2].x1, 300.0f);
}

TEST(YoloDetectTest, DecodeHandlesASingleClassOutput) {
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.5f}, 0, 0, 100, 100);
  AddObject(output, 2, 1, {0.9f}, 50, 50, 60, 60);
  const std::vector<deploy::Detection> detections = Decode(output, 1);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_EQ(detections[0].class_index, 0);
  EXPECT_FLOAT_EQ(detections[0].score, 0.9f);
  EXPECT_EQ(detections[1].class_index, 0);
  EXPECT_FLOAT_EQ(detections[1].score, 0.5f);
}

TEST(YoloDetectTest, DecodeMapsBoxesBackToTheOriginalImage) {
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.9f}, 100, 40, 300, 140);
  AddObject(output, 2, 1, {0.8f}, 200, 140, 300, 240);
  const deploy::LetterboxInfo letterbox{0.5f, 100, 40};
  const std::vector<deploy::Detection> detections = deploy::YoloDetect::Decode(
      output, 1, 2, letterbox, cv::Size(1280, 960), kConf, kIou, kMaxDet);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_FLOAT_EQ(detections[0].x1, 0.0f);
  EXPECT_FLOAT_EQ(detections[0].y1, 0.0f);
  EXPECT_FLOAT_EQ(detections[0].x2, 400.0f);
  EXPECT_FLOAT_EQ(detections[0].y2, 200.0f);
  EXPECT_FLOAT_EQ(detections[1].x1, 200.0f);
  EXPECT_FLOAT_EQ(detections[1].y1, 200.0f);
  EXPECT_FLOAT_EQ(detections[1].x2, 400.0f);
  EXPECT_FLOAT_EQ(detections[1].y2, 400.0f);
}

TEST(YoloDetectTest, DecodeClipsBoxesToTheOriginalImage) {
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.9f}, -10, -10, 200, 80);
  AddObject(output, 2, 1, {0.8f}, 150, 60, 200, 90);
  const std::vector<deploy::Detection> detections =
      deploy::YoloDetect::Decode(output, 1, 2, kIdentity, cv::Size(100, 50), kConf, kIou, kMaxDet);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_FLOAT_EQ(detections[0].x1, 0.0f);
  EXPECT_FLOAT_EQ(detections[0].y1, 0.0f);
  EXPECT_FLOAT_EQ(detections[0].x2, 100.0f);
  EXPECT_FLOAT_EQ(detections[0].y2, 50.0f);
  EXPECT_FLOAT_EQ(detections[1].x1, 100.0f);
  EXPECT_FLOAT_EQ(detections[1].y1, 50.0f);
  EXPECT_FLOAT_EQ(detections[1].x2, 100.0f);
  EXPECT_FLOAT_EQ(detections[1].y2, 50.0f);
}

TEST(YoloDetectTest, DecodeUndoesTheLetterboxOfTheBusImage) {
  cv::Mat image(1080, 810, CV_8UC3, cv::Scalar(0, 0, 0));
  deploy::LetterboxInfo letterbox;
  deploy::Letterbox::Resize(image, 640, letterbox);
  ASSERT_EQ(letterbox.left, 80);
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.9f}, 80, 0, 560, 640);
  AddObject(output, 2, 1, {0.8f}, 0, 0, 80, 640);
  const std::vector<deploy::Detection> detections =
      deploy::YoloDetect::Decode(output, 1, 2, letterbox, image.size(), kConf, kIou, kMaxDet);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_NEAR(detections[0].x1, 0.0f, 1e-3f);
  EXPECT_NEAR(detections[0].y1, 0.0f, 1e-3f);
  EXPECT_NEAR(detections[0].x2, 810.0f, 1e-2f);
  EXPECT_NEAR(detections[0].y2, 1080.0f, 1e-2f);
  EXPECT_FLOAT_EQ(detections[1].x1, 0.0f);
  EXPECT_FLOAT_EQ(detections[1].x2, 0.0f);
}

TEST(YoloDetectTest, DecodeUndoesTheLetterboxOfALandscapeImage) {
  cv::Mat image(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  deploy::LetterboxInfo letterbox;
  deploy::Letterbox::Resize(image, 640, letterbox);
  ASSERT_EQ(letterbox.top, 80);
  std::vector<float> output = MakeOutput(1, 2);
  AddObject(output, 2, 0, {0.9f}, 0, 80, 640, 560);
  AddObject(output, 2, 1, {0.8f}, 100, 0, 200, 80);
  const std::vector<deploy::Detection> detections =
      deploy::YoloDetect::Decode(output, 1, 2, letterbox, image.size(), kConf, kIou, kMaxDet);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_FLOAT_EQ(detections[0].x1, 0.0f);
  EXPECT_FLOAT_EQ(detections[0].y1, 0.0f);
  EXPECT_FLOAT_EQ(detections[0].x2, 640.0f);
  EXPECT_FLOAT_EQ(detections[0].y2, 480.0f);
  EXPECT_FLOAT_EQ(detections[1].y1, 0.0f);
  EXPECT_FLOAT_EQ(detections[1].y2, 0.0f);
}

TEST(YoloDetectTest, DecodeReadsTheLastAnchorOfARealOutput) {
  std::vector<float> output = MakeOutput(80, 8400);
  std::vector<float> scores(80, 0.0f);
  scores[5] = 0.3f;
  scores[56] = 0.9f;
  AddObject(output, 8400, 8399, scores, 10, 20, 30, 40);
  AddObject(output, 8400, 0, {0.5f}, 100, 100, 200, 200);
  const std::vector<deploy::Detection> detections = Decode(output, 80);
  ASSERT_EQ(detections.size(), 2u);
  EXPECT_EQ(detections[0].class_index, 56);
  EXPECT_FLOAT_EQ(detections[0].score, 0.9f);
  EXPECT_FLOAT_EQ(detections[0].x2, 30.0f);
  EXPECT_EQ(detections[1].class_index, 0);
}

TEST(YoloDetectTest, DecodeThrowsOnMismatchedSizesAndArguments) {
  const std::vector<float> output = MakeOutput(2, 3);
  EXPECT_THROW(
      deploy::YoloDetect::Decode(output, 2, 4, kIdentity, kImageSize, kConf, kIou, kMaxDet),
      std::invalid_argument);
  EXPECT_THROW(Decode(output, 3), std::invalid_argument);
  EXPECT_THROW(Decode(output, 2, -0.1f), std::invalid_argument);
  EXPECT_THROW(Decode(output, 2, 1.1f), std::invalid_argument);
  EXPECT_THROW(Decode(output, 2, kConf, -0.1f), std::invalid_argument);
  EXPECT_THROW(Decode(output, 2, kConf, 1.5f), std::invalid_argument);
  EXPECT_THROW(Decode(output, 2, kConf, kIou, 0), std::invalid_argument);
  EXPECT_THROW(
      deploy::YoloDetect::Decode(output, 0, 3, kIdentity, kImageSize, kConf, kIou, kMaxDet),
      std::invalid_argument);
  EXPECT_THROW(
      deploy::YoloDetect::Decode(output, 2, 0, kIdentity, kImageSize, kConf, kIou, kMaxDet),
      std::invalid_argument);
  EXPECT_THROW(deploy::YoloDetect::Decode(std::vector<float>(), 2, 0, kIdentity, kImageSize, kConf,
                                          kIou, kMaxDet),
               std::invalid_argument);
  EXPECT_THROW(deploy::YoloDetect::Decode(std::vector<float>(12, 0.0f), 0, 3, kIdentity, kImageSize,
                                          kConf, kIou, kMaxDet),
               std::invalid_argument);
  EXPECT_NO_THROW(Decode(output, 2));
}

TEST(YoloDetectTest, DecodeAcceptsASpanIntoALargerBuffer) {
  std::vector<float> output = MakeOutput(2, 3);
  AddObject(output, 3, 0, {0.3f, 0.8f}, 90, 90, 110, 110);
  AddObject(output, 3, 2, {0.7f, 0.1f}, 10, 10, 50, 50);
  std::vector<float> buffer(5, -1.0f);
  buffer.insert(buffer.end(), output.begin(), output.end());
  buffer.insert(buffer.end(), 4, -1.0f);
  const std::vector<deploy::Detection> expected = Decode(output, 2);
  ASSERT_EQ(expected.size(), 2u);
  const std::span<const float> view(buffer.data() + 5, output.size());
  const std::vector<deploy::Detection> detections =
      deploy::YoloDetect::Decode(view, 2, 3, kIdentity, kImageSize, kConf, kIou, kMaxDet);
  ASSERT_EQ(detections.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_EQ(detections[i].class_index, expected[i].class_index);
    EXPECT_FLOAT_EQ(detections[i].score, expected[i].score);
    EXPECT_FLOAT_EQ(detections[i].x1, expected[i].x1);
    EXPECT_FLOAT_EQ(detections[i].y1, expected[i].y1);
    EXPECT_FLOAT_EQ(detections[i].x2, expected[i].x2);
    EXPECT_FLOAT_EQ(detections[i].y2, expected[i].y2);
  }
  EXPECT_THROW((void)deploy::YoloDetect::Decode(std::span<const float>(buffer), 2, 3, kIdentity,
                                                kImageSize, kConf, kIou, kMaxDet),
               std::invalid_argument);
  EXPECT_THROW((void)deploy::YoloDetect::Decode(std::span<const float>(), 2, 3, kIdentity,
                                                kImageSize, kConf, kIou, kMaxDet),
               std::invalid_argument);
}

TEST(YoloDetectTest, ToLabelFileWritesNormalizedLinesWithFiveDecimals) {
  EXPECT_TRUE(deploy::YoloDetect::ToLabelFile({}, cv::Size(100, 50)).empty());

  const std::vector<deploy::Detection> detections{{0.0f, 0.0f, 100.0f, 50.0f, 0.5f, 3},
                                                  {200.0f, 100.0f, 400.0f, 200.0f, 0.890207f, 56}};
  EXPECT_EQ(deploy::YoloDetect::ToLabelFile(detections, cv::Size(400, 200)),
            "3 0.12500 0.12500 0.25000 0.25000 0.50000\n"
            "56 0.75000 0.75000 0.50000 0.50000 0.89021\n");
  EXPECT_THROW((void)deploy::YoloDetect::ToLabelFile(detections, cv::Size(0, 200)),
               std::invalid_argument);
  EXPECT_THROW((void)deploy::YoloDetect::ToLabelFile(detections, cv::Size(400, -1)),
               std::invalid_argument);
}

std::shared_ptr<deploy::ModelDeploy> GetOrLoadYolo() {
  static const std::shared_ptr<deploy::ModelDeploy> model = [] {
    const char* model_path = std::getenv("CVMODELDEPLOY_YOLO_ONNX");
    if (model_path == nullptr) {
      return std::shared_ptr<deploy::ModelDeploy>{};
    }
    auto result = std::make_shared<deploy::ModelDeploy>();
    result->LoadModel(model_path);
    return result;
  }();
  return model;
}

struct ReferenceDetection {
  int class_index;
  float score;
  float x1;
  float y1;
  float x2;
  float y2;
};

constexpr float kBoxTolerance = 3.0f;
constexpr float kScoreTolerance = 0.03f;
constexpr ReferenceDetection kUltralyticsBusReference[] = {
    {0, 0.890207f, 670.449f, 380.558f, 809.919f, 879.651f},
    {0, 0.883279f, 221.676f, 407.420f, 343.784f, 856.186f},
    {0, 0.878442f, 50.682f, 397.299f, 244.398f, 905.376f},
    {5, 0.843369f, 31.489f, 230.743f, 801.414f, 775.780f},
    {0, 0.436308f, 0.450f, 549.838f, 57.769f, 868.300f},
};

TEST(YoloDetectGpuTest, EndToEndDetectsTheBusImageWithTensorRT) {
  const std::shared_ptr<deploy::ModelDeploy> model = GetOrLoadYolo();
  if (!model) {
    GTEST_SKIP() << kSkipMessage;
  }
  const std::vector<deploy::TensorInfo> input_infos = model->InputInfos();
  const std::vector<deploy::TensorInfo> output_infos = model->OutputInfos();
  ASSERT_EQ(input_infos.size(), 1u);
  ASSERT_EQ(output_infos.size(), 1u);
  EXPECT_EQ(input_infos[0].shape, (std::vector<int64_t>{1, 3, 640, 640}));
  EXPECT_EQ(output_infos[0].shape, (std::vector<int64_t>{1, 84, 8400}));

  cv::Mat image = cv::imread(YOLO_TEST_ASSET, cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());
  deploy::LetterboxInfo letterbox;
  const cv::Mat padded = deploy::Letterbox::Resize(image, 640, letterbox);
  const std::vector<float> blob = deploy::Letterbox::ToBlob(padded);
  ASSERT_EQ(blob.size(), deploy::NumElements(input_infos[0].shape));
  std::vector<deploy::Tensor> outputs =
      model->Inference({deploy::MakeTensorView(blob, input_infos[0].shape)});
  ASSERT_EQ(outputs.size(), 1u);
  const std::vector<float> output = deploy::FromTensor<float>(outputs.front());
  ASSERT_EQ(output.size(), 84u * 8400u);

  const std::vector<deploy::Detection> detections =
      deploy::YoloDetect::Decode(output, 80, 8400, letterbox, image.size(), kConf, kIou, kMaxDet);
  ASSERT_EQ(detections.size(), std::size(kUltralyticsBusReference));
  for (size_t i = 0; i < detections.size() && i < std::size(kUltralyticsBusReference); ++i) {
    const deploy::Detection& detection = detections[i];
    const ReferenceDetection& reference = kUltralyticsBusReference[i];
    SCOPED_TRACE(i);
    EXPECT_GE(detection.x1, 0.0f);
    EXPECT_GE(detection.y1, 0.0f);
    EXPECT_LE(detection.x2, static_cast<float>(image.cols));
    EXPECT_LE(detection.y2, static_cast<float>(image.rows));
    EXPECT_GT(detection.x2, detection.x1);
    EXPECT_GT(detection.y2, detection.y1);
    EXPECT_EQ(detection.class_index, reference.class_index);
    EXPECT_NEAR(detection.score, reference.score, kScoreTolerance);
    EXPECT_NEAR(detection.x1, reference.x1, kBoxTolerance);
    EXPECT_NEAR(detection.y1, reference.y1, kBoxTolerance);
    EXPECT_NEAR(detection.x2, reference.x2, kBoxTolerance);
    EXPECT_NEAR(detection.y2, reference.y2, kBoxTolerance);
    std::cout << "  " << coco_labels[detection.class_index] << ' ' << detection.score << " ["
              << detection.x1 << ", " << detection.y1 << ", " << detection.x2 << ", "
              << detection.y2 << "]" << std::endl;
  }
  for (size_t i = 1; i < detections.size(); ++i) {
    EXPECT_GE(detections[i - 1].score, detections[i].score);
  }
}

}
