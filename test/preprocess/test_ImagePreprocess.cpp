#include "preprocess/ImagePreprocess.h"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "common/CommonDefine.h"

namespace {

constexpr int kTargetH = 224;
constexpr int kTargetW = 224;

cv::Mat MakeUniformBgr(int h, int w, int b, int g, int r) {
  cv::Mat img(h, w, CV_8UC3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      img.at<cv::Vec3b>(y, x) =
          cv::Vec3b(static_cast<uchar>(b), static_cast<uchar>(g), static_cast<uchar>(r));
    }
  }
  return img;
}

TEST(ImagePreprocessTest, PathPreprocessReturnsNormalizedChwBlob) {
  const std::vector<float> blob =
      deploy::ImagePreprocess::PreprocessImage(TEST_ASSET, kTargetH, kTargetW);
  ASSERT_EQ(blob.size(), static_cast<size_t>(kChannelNum) * kTargetH * kTargetW);
  for (float v : blob) {
    EXPECT_GE(v, -3.0f);
    EXPECT_LE(v, 3.0f);
  }
}

TEST(ImagePreprocessTest, PathPreprocessBadPathThrows) {
  EXPECT_THROW(
      deploy::ImagePreprocess::PreprocessImage("/nonexistent/no_such.jpg", kTargetH, kTargetW),
      std::runtime_error);
}

TEST(ImagePreprocessTest, MatOverloadOutputsRgbPlanesWithoutNormalize) {
  cv::Mat img = MakeUniformBgr(6, 4, 10, 100, 200);
  const std::vector<float> blob = deploy::ImagePreprocess::PreprocessImage(img, 6, 4, false);
  ASSERT_EQ(blob.size(), static_cast<size_t>(3) * 6 * 4);
  EXPECT_NEAR(blob[0], 200.0f, 1e-4);
  EXPECT_NEAR(blob[24], 100.0f, 1e-4);
  EXPECT_NEAR(blob[48], 10.0f, 1e-4);
}

TEST(ImagePreprocessTest, MatOverloadNormalizesWithImageNetStats) {
  cv::Mat img = MakeUniformBgr(4, 4, 10, 100, 200);
  const std::vector<float> blob = deploy::ImagePreprocess::PreprocessImage(img, 4, 4, true);
  ASSERT_EQ(blob.size(), static_cast<size_t>(3) * 4 * 4);
  EXPECT_NEAR(blob[0], (200.0f / 255.0f - 0.485f) / 0.229f, 1e-4);
  EXPECT_NEAR(blob[16], (100.0f / 255.0f - 0.456f) / 0.224f, 1e-4);
  EXPECT_NEAR(blob[32], (10.0f / 255.0f - 0.406f) / 0.225f, 1e-4);
}

TEST(ImagePreprocessTest, MatOverloadChwLayoutIsRowMajorWithinPlane) {
  cv::Mat img(6, 4, CV_8UC3);
  for (int y = 0; y < 6; ++y) {
    for (int x = 0; x < 4; ++x) {
      img.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, static_cast<uchar>(y * 40 + x));
    }
  }
  const std::vector<float> blob = deploy::ImagePreprocess::PreprocessImage(img, 6, 4, false);
  ASSERT_EQ(blob.size(), static_cast<size_t>(3) * 6 * 4);
  for (int y = 0; y < 6; ++y) {
    for (int x = 0; x < 4; ++x) {
      EXPECT_NEAR(blob[y * 4 + x], static_cast<float>(y * 40 + x), 1e-4);
    }
  }
}

}
