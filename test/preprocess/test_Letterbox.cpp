#include "preprocess/Letterbox.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace {

const cv::Vec3b kPad(114, 114, 114);
const cv::Vec3b kContent(30, 60, 90);

cv::Mat MakeUniform(int rows, int cols) {
  return cv::Mat(rows, cols, CV_8UC3, cv::Scalar(30, 60, 90));
}

cv::Mat ResizeUniform(int rows, int cols, int target, deploy::LetterboxInfo* info) {
  const cv::Mat padded = deploy::Letterbox::Resize(MakeUniform(rows, cols), target, *info);
  EXPECT_EQ(padded.rows, target);
  EXPECT_EQ(padded.cols, target);
  EXPECT_EQ(padded.type(), CV_8UC3);
  return padded;
}

TEST(LetterboxTest, ResizePadsLandscapeTopAndBottom) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(480, 640, 640, &info);
  EXPECT_FLOAT_EQ(info.gain, 1.0f);
  EXPECT_EQ(info.left, 0);
  EXPECT_EQ(info.top, 80);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 0), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(79, 639), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(80, 0), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(559, 639), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(560, 0), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(639, 639), kPad);
}

TEST(LetterboxTest, ResizePadsPortraitLeftAndRight) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(640, 480, 640, &info);
  EXPECT_FLOAT_EQ(info.gain, 1.0f);
  EXPECT_EQ(info.left, 80);
  EXPECT_EQ(info.top, 0);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 0), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(639, 79), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 80), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(639, 559), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 560), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(639, 639), kPad);
}

TEST(LetterboxTest, ResizePutsTheExtraOddPixelAtTheEnd) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(481, 640, 640, &info);
  EXPECT_EQ(info.top, 79);
  EXPECT_EQ(padded.at<cv::Vec3b>(78, 0), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(79, 0), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(559, 0), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(560, 0), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(639, 0), kPad);
}

TEST(LetterboxTest, ResizePutsTheExtraOddPixelAtTheRight) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(640, 481, 640, &info);
  EXPECT_EQ(info.left, 79);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 78), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 79), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 559), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 560), kPad);
}

TEST(LetterboxTest, ResizeScalesUpAndKeepsTheAspectRatio) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(240, 320, 640, &info);
  EXPECT_FLOAT_EQ(info.gain, 2.0f);
  EXPECT_EQ(info.left, 0);
  EXPECT_EQ(info.top, 80);
  EXPECT_EQ(padded.at<cv::Vec3b>(79, 0), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(80, 0), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(559, 639), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(560, 0), kPad);
}

TEST(LetterboxTest, ResizeScalesDownWithTheBusImageGeometry) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(1080, 810, 640, &info);
  EXPECT_NEAR(info.gain, 640.0f / 1080.0f, 1e-7);
  EXPECT_EQ(info.left, 80);
  EXPECT_EQ(info.top, 0);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 79), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 80), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(639, 559), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 560), kPad);
}

TEST(LetterboxTest, ResizeRoundsTheScaledSizeInsteadOfTruncating) {
  deploy::LetterboxInfo wide;
  const cv::Mat landscape = ResizeUniform(1080, 811, 640, &wide);
  EXPECT_EQ(wide.left, 79);
  EXPECT_EQ(wide.top, 0);
  EXPECT_EQ(landscape.at<cv::Vec3b>(0, 78), kPad);
  EXPECT_EQ(landscape.at<cv::Vec3b>(0, 79), kContent);
  EXPECT_EQ(landscape.at<cv::Vec3b>(639, 559), kContent);
  EXPECT_EQ(landscape.at<cv::Vec3b>(639, 560), kPad);

  deploy::LetterboxInfo tall;
  const cv::Mat portrait = ResizeUniform(811, 1080, 640, &tall);
  EXPECT_EQ(tall.left, 0);
  EXPECT_EQ(tall.top, 79);
  EXPECT_EQ(portrait.at<cv::Vec3b>(78, 639), kPad);
  EXPECT_EQ(portrait.at<cv::Vec3b>(79, 639), kContent);
  EXPECT_EQ(portrait.at<cv::Vec3b>(559, 0), kContent);
  EXPECT_EQ(portrait.at<cv::Vec3b>(560, 0), kPad);
}

TEST(LetterboxTest, ResizeRoundsHalfToEvenLikePython) {
  deploy::LetterboxInfo down;
  const cv::Mat two = ResizeUniform(8, 5, 4, &down);
  EXPECT_FLOAT_EQ(down.gain, 0.5f);
  EXPECT_EQ(down.left, 1);
  EXPECT_EQ(two.at<cv::Vec3b>(0, 0), kPad);
  EXPECT_EQ(two.at<cv::Vec3b>(3, 1), kContent);
  EXPECT_EQ(two.at<cv::Vec3b>(0, 3), kPad);

  deploy::LetterboxInfo up;
  const cv::Mat four = ResizeUniform(8, 7, 4, &up);
  EXPECT_EQ(up.left, 0);
  EXPECT_EQ(four.at<cv::Vec3b>(0, 0), kContent);
  EXPECT_EQ(four.at<cv::Vec3b>(3, 3), kContent);

  deploy::LetterboxInfo transposed;
  const cv::Mat narrow = ResizeUniform(5, 8, 4, &transposed);
  EXPECT_EQ(transposed.top, 1);
  EXPECT_EQ(narrow.at<cv::Vec3b>(0, 0), kPad);
  EXPECT_EQ(narrow.at<cv::Vec3b>(1, 3), kContent);
  EXPECT_EQ(narrow.at<cv::Vec3b>(3, 0), kPad);
}

TEST(LetterboxTest, ResizeInterpolatesLinearly) {
  cv::Mat image(2, 2, CV_8UC3);
  image.at<cv::Vec3b>(0, 0) = cv::Vec3b(0, 0, 0);
  image.at<cv::Vec3b>(0, 1) = cv::Vec3b(255, 255, 255);
  image.at<cv::Vec3b>(1, 0) = cv::Vec3b(255, 255, 255);
  image.at<cv::Vec3b>(1, 1) = cv::Vec3b(0, 0, 0);
  deploy::LetterboxInfo info;
  const cv::Mat padded = deploy::Letterbox::Resize(image, 6, info);
  EXPECT_FLOAT_EQ(info.gain, 3.0f);
  EXPECT_EQ(padded.at<cv::Vec3b>(1, 1)[0], 0);
  EXPECT_EQ(padded.at<cv::Vec3b>(4, 4)[0], 0);
  EXPECT_GT(padded.at<cv::Vec3b>(2, 2)[0], 50);
  EXPECT_LT(padded.at<cv::Vec3b>(2, 2)[0], 200);
}

TEST(LetterboxTest, ResizeSquareNeedsNoPadding) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(640, 640, 640, &info);
  EXPECT_FLOAT_EQ(info.gain, 1.0f);
  EXPECT_EQ(info.left, 0);
  EXPECT_EQ(info.top, 0);
  EXPECT_EQ(padded.at<cv::Vec3b>(0, 0), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(639, 639), kContent);
}

TEST(LetterboxTest, ResizeToASmallerTargetHalvesTheImage) {
  deploy::LetterboxInfo info;
  const cv::Mat padded = ResizeUniform(480, 640, 320, &info);
  EXPECT_FLOAT_EQ(info.gain, 0.5f);
  EXPECT_EQ(info.left, 0);
  EXPECT_EQ(info.top, 40);
  EXPECT_EQ(padded.at<cv::Vec3b>(39, 0), kPad);
  EXPECT_EQ(padded.at<cv::Vec3b>(40, 0), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(279, 319), kContent);
  EXPECT_EQ(padded.at<cv::Vec3b>(280, 0), kPad);
}

TEST(LetterboxTest, ResizeLeavesTheInputUnchanged) {
  cv::Mat image = MakeUniform(240, 320);
  const cv::Mat before = image.clone();
  deploy::LetterboxInfo info;
  deploy::Letterbox::Resize(image, 640, info);
  EXPECT_EQ(cv::norm(image, before, cv::NORM_INF), 0.0);
}

TEST(LetterboxTest, ScaledSizeGivesTheResizeGeometry) {
  deploy::LetterboxInfo info;
  EXPECT_EQ(deploy::Letterbox::ScaledSize(cv::Size(810, 1080), 640, info), cv::Size(480, 640));
  EXPECT_FLOAT_EQ(info.gain, 640.0f / 1080.0f);
  EXPECT_EQ(info.left, 80);
  EXPECT_EQ(info.top, 0);
  EXPECT_EQ(deploy::Letterbox::ScaledSize(cv::Size(1080, 810), 640, info), cv::Size(640, 480));
  EXPECT_EQ(info.left, 0);
  EXPECT_EQ(info.top, 80);
  EXPECT_EQ(deploy::Letterbox::ScaledSize(cv::Size(640, 640), 640, info), cv::Size(640, 640));
  EXPECT_FLOAT_EQ(info.gain, 1.0f);
  EXPECT_EQ(info.left, 0);
  EXPECT_EQ(info.top, 0);
  EXPECT_EQ(deploy::Letterbox::ScaledSize(cv::Size(8, 5), 4, info), cv::Size(4, 2));
  EXPECT_EQ(info.left, 0);
  EXPECT_EQ(info.top, 1);

  EXPECT_THROW((deploy::Letterbox::ScaledSize(cv::Size(0, 0), 640, info)), std::runtime_error);
  EXPECT_THROW((deploy::Letterbox::ScaledSize(cv::Size(10, 10), 0, info)), std::runtime_error);
  EXPECT_THROW((deploy::Letterbox::ScaledSize(cv::Size(1, 2000), 640, info)), std::runtime_error);
  EXPECT_THROW((deploy::Letterbox::ScaledSize(cv::Size(2000, 1), 640, info)), std::runtime_error);
  EXPECT_THROW((deploy::Letterbox::Resize(MakeUniform(2000, 1), 640, info)), std::runtime_error);
}

TEST(LetterboxTest, ResizeThrowsOnAnEmptyImageOrABadTarget) {
  deploy::LetterboxInfo info;
  EXPECT_THROW(deploy::Letterbox::Resize(cv::Mat(), 640, info), std::runtime_error);
  EXPECT_THROW(deploy::Letterbox::Resize(MakeUniform(480, 640), 0, info), std::runtime_error);
}

TEST(LetterboxTest, ToBlobReturnsRgbPlanesDividedBy255) {
  cv::Mat image(2, 2, CV_8UC3);
  image.at<cv::Vec3b>(0, 0) = cv::Vec3b(0, 51, 102);
  image.at<cv::Vec3b>(0, 1) = cv::Vec3b(255, 0, 0);
  image.at<cv::Vec3b>(1, 0) = cv::Vec3b(0, 255, 0);
  image.at<cv::Vec3b>(1, 1) = cv::Vec3b(0, 0, 255);
  const std::vector<float> blob = deploy::Letterbox::ToBlob(image);
  ASSERT_EQ(blob.size(), 12u);
  EXPECT_FLOAT_EQ(blob[0], 102.0f / 255.0f);
  EXPECT_FLOAT_EQ(blob[1], 0.0f);
  EXPECT_FLOAT_EQ(blob[3], 1.0f);
  EXPECT_FLOAT_EQ(blob[4], 51.0f / 255.0f);
  EXPECT_FLOAT_EQ(blob[6], 1.0f);
  EXPECT_FLOAT_EQ(blob[8], 0.0f);
  EXPECT_FLOAT_EQ(blob[9], 1.0f);
  EXPECT_FLOAT_EQ(blob[10], 0.0f);
  EXPECT_FLOAT_EQ(blob[11], 0.0f);
}

TEST(LetterboxTest, ToBlobTurnsPaddingInto114Over255) {
  deploy::LetterboxInfo info;
  const cv::Mat padded =
      deploy::Letterbox::Resize(cv::Mat(480, 640, CV_8UC3, cv::Scalar(0, 0, 0)), 640, info);
  const std::vector<float> blob = deploy::Letterbox::ToBlob(padded);
  ASSERT_EQ(blob.size(), 640u * 640u * 3u);
  EXPECT_FLOAT_EQ(blob[0], 114.0f / 255.0f);
  EXPECT_FLOAT_EQ(blob[79 * 640], 114.0f / 255.0f);
  EXPECT_FLOAT_EQ(blob[80 * 640], 0.0f);
  EXPECT_FLOAT_EQ(blob[2 * 640 * 640 + 79 * 640], 114.0f / 255.0f);
  EXPECT_FLOAT_EQ(blob[2 * 640 * 640 + 80 * 640], 0.0f);
}

TEST(LetterboxTest, ToBlobReadsTheStepOfANonContinuousMat) {
  cv::Mat image(4, 4, CV_8UC3, cv::Scalar(10, 20, 30));
  image.at<cv::Vec3b>(1, 1) = cv::Vec3b(0, 51, 102);
  image.at<cv::Vec3b>(2, 2) = cv::Vec3b(0, 255, 0);
  const cv::Mat roi = image(cv::Rect(1, 1, 2, 2));
  ASSERT_FALSE(roi.isContinuous());
  const std::vector<float> blob = deploy::Letterbox::ToBlob(roi);
  ASSERT_EQ(blob.size(), 12u);
  EXPECT_FLOAT_EQ(blob[0], 102.0f / 255.0f);
  EXPECT_FLOAT_EQ(blob[3], 0.0f);
  EXPECT_FLOAT_EQ(blob[4], 51.0f / 255.0f);
  EXPECT_FLOAT_EQ(blob[7], 1.0f);
}

TEST(LetterboxTest, ToBlobRejectsEmptyAndNonBgrImages) {
  EXPECT_THROW(deploy::Letterbox::ToBlob(cv::Mat()), std::runtime_error);
  EXPECT_THROW(deploy::Letterbox::ToBlob(cv::Mat(4, 4, CV_8UC1, cv::Scalar(0))),
               std::runtime_error);
  EXPECT_THROW(deploy::Letterbox::ToBlob(cv::Mat(4, 4, CV_8UC4, cv::Scalar(0, 0, 0, 0))),
               std::runtime_error);
}

}
