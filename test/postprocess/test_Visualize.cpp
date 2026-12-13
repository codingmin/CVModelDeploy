#include "postprocess/Visualize.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

namespace {

const cv::Vec3b kBackground(100, 100, 100);
const std::vector<std::string_view> kLabels{"person", "bus"};

cv::Mat MakeCanvas(int rows, int cols) {
  return cv::Mat(rows, cols, CV_8UC3, cv::Scalar(100, 100, 100));
}

bool IsBackground(const cv::Mat& image, int y, int x) {
  return image.at<cv::Vec3b>(y, x) == kBackground;
}

size_t CountChangedOutside(const cv::Mat& image, const cv::Rect& rect) {
  size_t count = 0;
  for (int y = 0; y < image.rows; ++y) {
    for (int x = 0; x < image.cols; ++x) {
      if (!IsBackground(image, y, x) && !rect.contains(cv::Point(x, y))) {
        ++count;
      }
    }
  }
  return count;
}

bool AnyChangedIn(const cv::Mat& image, const cv::Rect& rect) {
  for (int y = rect.y; y < rect.y + rect.height; ++y) {
    for (int x = rect.x; x < rect.x + rect.width; ++x) {
      if (!IsBackground(image, y, x)) {
        return true;
      }
    }
  }
  return false;
}

size_t CountColor(const cv::Mat& image, const cv::Rect& rect, const cv::Vec3b& color) {
  size_t count = 0;
  for (int y = rect.y; y < rect.y + rect.height; ++y) {
    for (int x = rect.x; x < rect.x + rect.width; ++x) {
      if (image.at<cv::Vec3b>(y, x) == color) {
        ++count;
      }
    }
  }
  return count;
}

TEST(VisualizeTest, ClassColorCyclesThroughThePalette) {
  EXPECT_EQ(deploy::Visualize::ClassColor(0), cv::Scalar(0, 0, 255));
  EXPECT_EQ(deploy::Visualize::ClassColor(5), cv::Scalar(255, 0, 255));
  EXPECT_EQ(deploy::Visualize::ClassColor(6), deploy::Visualize::ClassColor(0));
  EXPECT_EQ(deploy::Visualize::ClassColor(81), deploy::Visualize::ClassColor(3));
  EXPECT_EQ(deploy::Visualize::ClassColor(84), deploy::Visualize::ClassColor(0));
  EXPECT_NE(deploy::Visualize::ClassColor(0), deploy::Visualize::ClassColor(1));
  EXPECT_NE(deploy::Visualize::ClassColor(0), deploy::Visualize::ClassColor(2));
}

TEST(VisualizeTest, FormatLabelUsesTheClassNameAndTwoDecimals) {
  const deploy::Detection detection{0.0f, 0.0f, 10.0f, 10.0f, 0.87654f, 0};
  EXPECT_EQ(deploy::Visualize::FormatLabel(detection, kLabels), "person 0.88");
  const deploy::Detection bus{0.0f, 0.0f, 10.0f, 10.0f, 1.0f, 1};
  EXPECT_EQ(deploy::Visualize::FormatLabel(bus, kLabels), "bus 1.00");
}

TEST(VisualizeTest, FormatLabelFallsBackToTheClassIndex) {
  const deploy::Detection detection{0.0f, 0.0f, 10.0f, 10.0f, 0.5f, 3};
  EXPECT_EQ(deploy::Visualize::FormatLabel(detection, {}), "class 3 0.50");
  EXPECT_EQ(deploy::Visualize::FormatLabel(detection, kLabels), "class 3 0.50");
  const deploy::Detection unknown{0.0f, 0.0f, 10.0f, 10.0f, 0.5f, -1};
  EXPECT_EQ(deploy::Visualize::FormatLabel(unknown, kLabels), "class -1 0.50");
}

TEST(VisualizeTest, DrawLabelStaysInsideTheImage) {
  cv::Mat image = MakeCanvas(200, 300);
  const cv::Rect box =
      deploy::Visualize::DrawLabel(image, "person 0.94", cv::Point(10, 20), cv::Scalar(0, 0, 255));
  EXPECT_EQ(box.tl(), cv::Point(10, 20));
  EXPECT_EQ(box & cv::Rect(0, 0, 300, 200), box);
  EXPECT_EQ(CountChangedOutside(image, box), 0u);
  EXPECT_EQ(image.at<cv::Vec3b>(box.y, box.x), cv::Vec3b(0, 0, 255));
  EXPECT_NE(image.at<cv::Vec3b>(box.y + box.height / 2, box.x + 1), kBackground);
}

TEST(VisualizeTest, DrawLabelWritesWhiteText) {
  cv::Mat image = MakeCanvas(810, 1080);
  const cv::Rect box =
      deploy::Visualize::DrawLabel(image, "person 0.94", cv::Point(10, 20), cv::Scalar(0, 0, 255));
  EXPECT_GT(CountColor(image, box, cv::Vec3b(255, 255, 255)), 0u);
}

TEST(VisualizeTest, DrawLabelClampsAnOriginOutsideTheImage) {
  cv::Mat image = MakeCanvas(200, 300);
  const cv::Rect box = deploy::Visualize::DrawLabel(image, "person 0.94", cv::Point(299, 199),
                                                    cv::Scalar(0, 0, 255));
  EXPECT_EQ(box.br(), cv::Point(300, 200));
  EXPECT_EQ(CountChangedOutside(image, box), 0u);

  cv::Mat corner = MakeCanvas(200, 300);
  const cv::Rect clamped = deploy::Visualize::DrawLabel(corner, "person 0.94", cv::Point(-50, -50),
                                                        cv::Scalar(0, 0, 255));
  EXPECT_EQ(clamped.tl(), cv::Point(0, 0));
  EXPECT_EQ(CountChangedOutside(corner, clamped), 0u);
}

TEST(VisualizeTest, DrawLabelShrinksTextWiderThanTheImage) {
  const std::string text(80, 'a');
  cv::Mat wide = MakeCanvas(60, 2000);
  const cv::Rect full =
      deploy::Visualize::DrawLabel(wide, text, cv::Point(0, 0), cv::Scalar(0, 0, 255));
  cv::Mat image = MakeCanvas(60, 120);
  const cv::Rect box =
      deploy::Visualize::DrawLabel(image, text, cv::Point(0, 0), cv::Scalar(0, 0, 255));
  EXPECT_LT(box.height, full.height);
  EXPECT_LT(box.width, full.width);
  EXPECT_EQ(box.x, 0);
  EXPECT_LE(box.width, 120);
  EXPECT_EQ(box & cv::Rect(0, 0, 120, 60), box);
  EXPECT_EQ(CountChangedOutside(image, box), 0u);
}

TEST(VisualizeTest, DrawDetectionsColorsTheBoxEdgesAndTheLabelAbove) {
  cv::Mat image = MakeCanvas(200, 300);
  const std::vector<deploy::Detection> detections{{50.0f, 60.0f, 150.0f, 160.0f, 0.9f, 0}};
  deploy::Visualize::DrawDetections(image, detections, kLabels);
  EXPECT_FALSE(IsBackground(image, 100, 50));
  EXPECT_FALSE(IsBackground(image, 60, 100));
  EXPECT_FALSE(IsBackground(image, 100, 149));
  EXPECT_FALSE(IsBackground(image, 159, 100));
  EXPECT_TRUE(IsBackground(image, 100, 150));
  EXPECT_TRUE(IsBackground(image, 160, 100));
  EXPECT_TRUE(IsBackground(image, 100, 100));
  EXPECT_TRUE(IsBackground(image, 190, 290));
  EXPECT_TRUE(IsBackground(image, 199, 299));
  EXPECT_TRUE(AnyChangedIn(image, cv::Rect(50, 0, 100, 58)));
  EXPECT_FALSE(AnyChangedIn(image, cv::Rect(50, 59, 100, 1)));
}

TEST(VisualizeTest, DrawDetectionsRoundsFractionalBoxCoordinates) {
  cv::Mat image = MakeCanvas(200, 300);
  const std::vector<deploy::Detection> detections{{49.6f, 59.6f, 149.6f, 159.6f, 0.9f, 0}};
  deploy::Visualize::DrawDetections(image, detections, kLabels);
  EXPECT_FALSE(IsBackground(image, 100, 50));
  EXPECT_FALSE(IsBackground(image, 60, 100));
  EXPECT_FALSE(IsBackground(image, 100, 149));
  EXPECT_FALSE(IsBackground(image, 159, 100));
  EXPECT_TRUE(IsBackground(image, 100, 150));
  EXPECT_TRUE(IsBackground(image, 160, 100));
  EXPECT_TRUE(IsBackground(image, 100, 100));
  EXPECT_TRUE(IsBackground(image, 100, 49));
}

TEST(VisualizeTest, DrawDetectionsPutsTheLabelInsideWhenTheBoxTouchesTheTop) {
  cv::Mat image = MakeCanvas(200, 300);
  const std::vector<deploy::Detection> detections{{50.0f, 0.0f, 150.0f, 100.0f, 0.9f, 0}};
  deploy::Visualize::DrawDetections(image, detections, kLabels);
  EXPECT_TRUE(AnyChangedIn(image, cv::Rect(52, 2, 96, 14)));
}

TEST(VisualizeTest, DrawDetectionsIgnoresAnEmptyList) {
  cv::Mat image = MakeCanvas(200, 300);
  deploy::Visualize::DrawDetections(image, {}, kLabels);
  EXPECT_EQ(CountChangedOutside(image, cv::Rect(0, 0, 0, 0)), 0u);
}

TEST(VisualizeTest, DrawDetectionsClipsABoxToTheImage) {
  cv::Mat image = MakeCanvas(200, 300);
  const std::vector<deploy::Detection> detections{{-20.0f, 40.0f, 60.0f, 120.0f, 0.9f, 0}};
  deploy::Visualize::DrawDetections(image, detections, kLabels);
  EXPECT_FALSE(IsBackground(image, 40, 0));
  EXPECT_FALSE(IsBackground(image, 80, 0));
  EXPECT_FALSE(IsBackground(image, 119, 59));
  EXPECT_FALSE(IsBackground(image, 100, 0));
  EXPECT_TRUE(IsBackground(image, 120, 60));
  EXPECT_TRUE(IsBackground(image, 199, 299));
  EXPECT_TRUE(IsBackground(image, 199, 59));
  EXPECT_TRUE(IsBackground(image, 39, 299));
  EXPECT_TRUE(AnyChangedIn(image, cv::Rect(2, 26, 50, 12)));
}

TEST(VisualizeTest, DrawDetectionsSkipsABoxOutsideTheImage) {
  cv::Mat image = MakeCanvas(200, 300);
  const std::vector<deploy::Detection> detections{{400.0f, 400.0f, 500.0f, 500.0f, 0.9f, 0}};
  deploy::Visualize::DrawDetections(image, detections, kLabels);
  EXPECT_EQ(CountChangedOutside(image, cv::Rect(0, 0, 0, 0)), 0u);
}

TEST(VisualizeTest, DrawDetectionsClipsABoxLargerThanTheImage) {
  cv::Mat image = MakeCanvas(200, 300);
  const std::vector<deploy::Detection> detections{{-10.0f, -10.0f, 400.0f, 300.0f, 0.9f, 0}};
  deploy::Visualize::DrawDetections(image, detections, kLabels);
  EXPECT_FALSE(IsBackground(image, 0, 0));
  EXPECT_FALSE(IsBackground(image, 199, 299));
  EXPECT_TRUE(IsBackground(image, 100, 150));
}

TEST(VisualizeTest, DrawFunctionsThrowOnAnEmptyImage) {
  cv::Mat image;
  const std::vector<deploy::Detection> detections{{0.0f, 0.0f, 10.0f, 10.0f, 0.9f, 0}};
  EXPECT_THROW(
      deploy::Visualize::DrawLabel(image, "person 0.94", cv::Point(0, 0), cv::Scalar(0, 0, 255)),
      std::runtime_error);
  EXPECT_THROW(deploy::Visualize::DrawDetections(image, detections, kLabels), std::runtime_error);
}

}
