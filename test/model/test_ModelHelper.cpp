#include "model/ModelHelper.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "deploy/ModelDeploy.h"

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

TEST(ModelHelperTest, ImageViewAndImageInputHaveExpectedDefaults) {
  const deploy::ImageView view;
  EXPECT_EQ(view.data, nullptr);
  EXPECT_EQ(view.width, 0);
  EXPECT_EQ(view.height, 0);
  EXPECT_EQ(view.channels, 3);
  EXPECT_EQ(view.step, 0u);
  EXPECT_EQ(view.format, deploy::PixelFormat::kBGR8);

  const deploy::ImageInput input;
  EXPECT_EQ(input.image.data, nullptr);
  EXPECT_TRUE(input.source_id.empty());
}

TEST(ModelHelperTest, ToCvMatBgrHandlesBgr8ZeroCopyAndOwnCopy) {
  std::vector<uint8_t> pixels{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  const deploy::ImageView view{pixels.data(), 2, 2, 3, 0, deploy::PixelFormat::kBGR8};

  const cv::Mat borrowed = deploy::ToCvMatBgr(view, false);
  EXPECT_EQ(borrowed.rows, 2);
  EXPECT_EQ(borrowed.cols, 2);
  EXPECT_EQ(borrowed.type(), CV_8UC3);
  EXPECT_EQ(borrowed.data, pixels.data());
  EXPECT_EQ(borrowed.at<cv::Vec3b>(0, 0), cv::Vec3b(10, 20, 30));
  EXPECT_EQ(borrowed.at<cv::Vec3b>(1, 1), cv::Vec3b(100, 110, 120));

  const cv::Mat owned = deploy::ToCvMatBgr(view, true);
  EXPECT_NE(owned.data, pixels.data());
  pixels[0] = 255;
  EXPECT_EQ(owned.at<cv::Vec3b>(0, 0), cv::Vec3b(10, 20, 30));
}

TEST(ModelHelperTest, ToCvMatBgrConvertsRgb8ToBgr) {
  const std::vector<uint8_t> rgb{10, 20, 30, 40, 50, 60};
  const deploy::ImageView view{rgb.data(), 2, 1, 3, 0, deploy::PixelFormat::kRGB8};

  const cv::Mat bgr = deploy::ToCvMatBgr(view, false);
  EXPECT_EQ(bgr.rows, 1);
  EXPECT_EQ(bgr.cols, 2);
  EXPECT_EQ(bgr.type(), CV_8UC3);
  EXPECT_NE(bgr.data, rgb.data());
  EXPECT_EQ(bgr.at<cv::Vec3b>(0, 0), cv::Vec3b(30, 20, 10));
  EXPECT_EQ(bgr.at<cv::Vec3b>(0, 1), cv::Vec3b(60, 50, 40));
}

TEST(ModelHelperTest, ToCvMatBgrSupportsPaddedRowStep) {
  std::vector<uint8_t> buf(2 * 10, 255);
  buf[0] = 1;
  buf[1] = 2;
  buf[2] = 3;
  buf[3] = 4;
  buf[4] = 5;
  buf[5] = 6;
  buf[10] = 7;
  buf[11] = 8;
  buf[12] = 9;
  buf[13] = 10;
  buf[14] = 11;
  buf[15] = 12;

  const deploy::ImageView bgr_view{buf.data(), 2, 2, 3, 10, deploy::PixelFormat::kBGR8};
  const cv::Mat bgr = deploy::ToCvMatBgr(bgr_view, true);
  EXPECT_EQ(bgr.at<cv::Vec3b>(0, 0), cv::Vec3b(1, 2, 3));
  EXPECT_EQ(bgr.at<cv::Vec3b>(0, 1), cv::Vec3b(4, 5, 6));
  EXPECT_EQ(bgr.at<cv::Vec3b>(1, 0), cv::Vec3b(7, 8, 9));
  EXPECT_EQ(bgr.at<cv::Vec3b>(1, 1), cv::Vec3b(10, 11, 12));

  const deploy::ImageView rgb_view{buf.data(), 2, 2, 3, 10, deploy::PixelFormat::kRGB8};
  const cv::Mat converted = deploy::ToCvMatBgr(rgb_view, false);
  EXPECT_EQ(converted.at<cv::Vec3b>(1, 1), cv::Vec3b(12, 11, 10));
}

TEST(ModelHelperTest, ToCvMatBgrRejectsInvalidViews) {
  const std::vector<uint8_t> pixels(4 * 4 * 3, 0);

  EXPECT_THROW((void)deploy::ToCvMatBgr({nullptr, 4, 4, 3, 0, deploy::PixelFormat::kBGR8}),
               std::invalid_argument);
  EXPECT_THROW((void)deploy::ToCvMatBgr({pixels.data(), 0, 4, 3, 0, deploy::PixelFormat::kBGR8}),
               std::invalid_argument);
  EXPECT_THROW((void)deploy::ToCvMatBgr({pixels.data(), -1, 4, 3, 0, deploy::PixelFormat::kBGR8}),
               std::invalid_argument);
  EXPECT_THROW((void)deploy::ToCvMatBgr({pixels.data(), 4, 0, 3, 0, deploy::PixelFormat::kBGR8}),
               std::invalid_argument);
  EXPECT_THROW((void)deploy::ToCvMatBgr({pixels.data(), 4, -2, 3, 0, deploy::PixelFormat::kBGR8}),
               std::invalid_argument);
  for (int bad_channels : {0, 1, 4, -3}) {
    EXPECT_THROW((void)deploy::ToCvMatBgr(
                     {pixels.data(), 4, 4, bad_channels, 0, deploy::PixelFormat::kBGR8}),
                 std::invalid_argument);
  }
  EXPECT_THROW((void)deploy::ToCvMatBgr({pixels.data(), 4, 4, 3, 11, deploy::PixelFormat::kBGR8}),
               std::invalid_argument);
  EXPECT_THROW((void)deploy::ToCvMatBgr({pixels.data(), 4, 4, 3, 1, deploy::PixelFormat::kBGR8}),
               std::invalid_argument);
  EXPECT_THROW(
      (void)deploy::ToCvMatBgr({pixels.data(), 4, 4, 3, 0, static_cast<deploy::PixelFormat>(99)}),
      std::invalid_argument);
}

TEST(ModelHelperTest, ValidateSaveDirAcceptsEmptyDirectoryAndMissingPath) {
  const std::filesystem::path asset(TEST_ASSET);
  EXPECT_NO_THROW(deploy::ValidateSaveDir({}));
  EXPECT_NO_THROW(deploy::ValidateSaveDir(asset.parent_path()));
  EXPECT_NO_THROW(deploy::ValidateSaveDir("/nonexistent/dir_to_create"));
}

TEST(ModelHelperTest, ValidateSaveDirRejectsAnExistingFile) {
  const std::string message = CatchRuntimeError([] { deploy::ValidateSaveDir(TEST_ASSET); });
  EXPECT_EQ(message, std::string("save_dir is not a directory: ") + TEST_ASSET);
}

TEST(ModelHelperTest, SaveAnnotatedKeepsAnExistingFileAndDefaultsJpgExtension) {
  const std::filesystem::path file(TEST_ASSET);
  bool annotate_called = false;
  const std::string note =
      deploy::SaveAnnotated(file.parent_path(), file.string(), [&annotate_called] {
        annotate_called = true;
        return cv::Mat(4, 4, CV_8UC3, cv::Scalar(0, 0, 0));
      });
  EXPECT_FALSE(annotate_called);
  EXPECT_EQ(note, "warn: already exists, not overwritten: " + file.string());

  const std::string stem_note =
      deploy::SaveAnnotated(file.parent_path(), file.stem().string(), [&annotate_called] {
        annotate_called = true;
        return cv::Mat(4, 4, CV_8UC3, cv::Scalar(0, 0, 0));
      });
  EXPECT_FALSE(annotate_called);
  EXPECT_EQ(stem_note, "warn: already exists, not overwritten: " + file.string());
}

TEST(ModelHelperTest, SaveAnnotatedRejectsInvalidSourceId) {
  const std::filesystem::path dir = std::filesystem::path(TEST_ASSET).parent_path();
  for (const char* bad_id : {"", "/", ".", "..", "dir/", "dir/.."}) {
    bool annotate_called = false;
    EXPECT_THROW((void)deploy::SaveAnnotated(dir, bad_id,
                                             [&annotate_called] {
                                               annotate_called = true;
                                               return cv::Mat(4, 4, CV_8UC3, cv::Scalar(0, 0, 0));
                                             }),
                 std::invalid_argument)
        << bad_id;
    EXPECT_FALSE(annotate_called) << bad_id;
  }
}

TEST(ModelHelperTest, ValidateSaveDirNamesTheOptionInTheMessage) {
  const std::string message =
      CatchRuntimeError([] { deploy::ValidateSaveDir(TEST_ASSET, "save_txt_dir"); });
  EXPECT_EQ(message, std::string("save_txt_dir is not a directory: ") + TEST_ASSET);
}

TEST(ModelHelperTest, SaveTextWritesTheContentUnderAStemTxtName) {
  TempDir dir("savetext_write");
  const std::filesystem::path target = dir.path() / "cam0_0001.txt";
  EXPECT_EQ(deploy::SaveText(dir.path(), "cam0_0001", "hello\n"), "saved: " + target.string());
  EXPECT_EQ(ReadAll(target), "hello\n");

  const std::filesystem::path frame = dir.path() / "frame_0007.txt";
  EXPECT_EQ(deploy::SaveText(dir.path(), "line1/frame_0007.jpg", ""), "saved: " + frame.string());
  EXPECT_TRUE(std::filesystem::exists(frame));
  EXPECT_EQ(ReadAll(frame), "");
}

TEST(ModelHelperTest, SaveTextKeepsAnExistingFile) {
  TempDir dir("savetext_keep");
  const std::filesystem::path target = dir.path() / "a.txt";
  (void)deploy::SaveText(dir.path(), "a.jpg", "first\n");
  EXPECT_EQ(deploy::SaveText(dir.path(), "a.png", "second\n"),
            "warn: already exists, not overwritten: " + target.string());
  EXPECT_EQ(ReadAll(target), "first\n");
}

TEST(ModelHelperTest, SaveTextRejectsInvalidSourceIdAndUnwritableDir) {
  TempDir dir("savetext_bad");
  for (const char* bad_id : {"", "/", ".", "..", "dir/", "dir/.."}) {
    EXPECT_THROW((void)deploy::SaveText(dir.path(), bad_id, "x"), std::invalid_argument) << bad_id;
  }
  EXPECT_EQ(
      CatchRuntimeError([&] { (void)deploy::SaveText("/nonexistent/dir_to_fail", "a.jpg", "x"); }),
      "Failed to write text: /nonexistent/dir_to_fail/a.txt");
  EXPECT_TRUE(std::filesystem::is_empty(dir.path()));
}

TEST(ModelHelperTest, RequireImageInputThrowsBeforeTheModelIsLoaded) {
  deploy::ModelDeploy model;
  const std::string message = CatchRuntimeError([&] { (void)deploy::RequireImageInput(model); });
  EXPECT_NE(message.find("engine is not built yet"), std::string::npos);
}

TEST(ModelHelperTest, RequireClassOutputShapeAcceptsValidAndRejectsInvalidShapes) {
  EXPECT_NO_THROW(deploy::RequireClassOutputShape({1, 1000}));
  EXPECT_NO_THROW(deploy::RequireClassOutputShape({1000}));

  const std::vector<std::vector<int64_t>> bad_shapes{
      {}, {1, 999}, {1, 1001}, {2, 500}, {2, 1000}, {1, 84, 8400}, {1, 1, 1000}, {-1, -1000},
  };
  for (const std::vector<int64_t>& shape : bad_shapes) {
    const std::string message = CatchRuntimeError([&] { deploy::RequireClassOutputShape(shape); });
    EXPECT_NE(message.find("unsupported output"), std::string::npos);
  }
}

TEST(ModelHelperTest, RequireDetectionOutputShapeAcceptsValidAndRejectsInvalidShapes) {
  EXPECT_NO_THROW(deploy::RequireDetectionOutputShape({1, 84, 8400}));
  EXPECT_NO_THROW(deploy::RequireDetectionOutputShape({1, 5, 1}));

  const std::vector<std::vector<int64_t>> bad_shapes{
      {}, {1, 1000}, {2, 84, 8400}, {1, 4, 8400}, {1, 84, 0}, {1, 84, -1}, {1, 84, 8400, 1},
  };
  for (const std::vector<int64_t>& shape : bad_shapes) {
    const std::string message =
        CatchRuntimeError([&] { deploy::RequireDetectionOutputShape(shape); });
    EXPECT_NE(message.find("unsupported output"), std::string::npos);
  }
}

}
