#include "app/AppCommon.h"

#include <algorithm>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

namespace {

struct Args {
  std::vector<std::string> text;
  std::vector<char*> argv;

  Args(std::initializer_list<std::string> list) : text(list) {
    for (std::string& item : text) {
      argv.push_back(item.data());
    }
  }

  int argc() const { return static_cast<int>(argv.size()); }
};

template <class Action>
std::string CatchRuntimeError(Action&& action) {
  try {
    action();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return {};
}

std::string ParseError(Args& args, std::span<const app::Option> options = {}) {
  return CatchRuntimeError(
      [&] { (void)app::ParseArguments(args.argc(), args.argv.data(), 224, options); });
}

TEST(AppCommonTest, HelpRequestedFindsHelpAnywhere) {
  Args without_help{"prog", "model.onnx", "a.jpg"};
  Args short_help{"prog", "-h"};
  Args long_help{"prog", "model.onnx", "a.jpg", "--help"};
  EXPECT_FALSE(app::HelpRequested(without_help.argc(), without_help.argv.data()));
  EXPECT_TRUE(app::HelpRequested(short_help.argc(), short_help.argv.data()));
  EXPECT_TRUE(app::HelpRequested(long_help.argc(), long_help.argv.data()));
}

TEST(AppCommonTest, ParseArgumentsReadsTheModelTheImagesAndTheOptions) {
  Args args{"prog", "model.onnx", "a.jpg", "b.jpg", "--imgsz", "320", "--save-dir", "runs"};
  const app::CommandLine command_line = app::ParseArguments(args.argc(), args.argv.data(), 224, {});
  EXPECT_EQ(command_line.model_path, "model.onnx");
  EXPECT_EQ(command_line.image_paths, (std::vector<std::string>{"a.jpg", "b.jpg"}));
  EXPECT_EQ(command_line.img_size, 320);
  EXPECT_EQ(command_line.save_dir, std::filesystem::path("runs"));
}

TEST(AppCommonTest, ParseArgumentsKeepsTheDefaultImgSizeAndNoSaveDir) {
  Args args{"prog", "model.onnx"};
  const app::CommandLine command_line = app::ParseArguments(args.argc(), args.argv.data(), 640, {});
  EXPECT_EQ(command_line.model_path, "model.onnx");
  EXPECT_TRUE(command_line.image_paths.empty());
  EXPECT_EQ(command_line.img_size, 640);
  EXPECT_TRUE(command_line.save_dir.empty());
}

TEST(AppCommonTest, ParseArgumentsTakesTheLastValueOfARepeatedOption) {
  Args args{"prog", "model.onnx", "--imgsz", "320", "--imgsz", "416"};
  const app::CommandLine command_line = app::ParseArguments(args.argc(), args.argv.data(), 224, {});
  EXPECT_EQ(command_line.img_size, 416);
}

TEST(AppCommonTest, ParseArgumentsRejectsAnUnknownOption) {
  Args with_value{"prog", "model.onnx", "a.jpg", "--save", "out"};
  Args without_value{"prog", "model.onnx", "a.jpg", "--save"};
  Args not_offered{"prog", "model.onnx", "a.jpg", "--conf"};
  EXPECT_EQ(ParseError(with_value), "unknown option: --save");
  EXPECT_EQ(ParseError(without_value), "unknown option: --save");
  EXPECT_EQ(ParseError(not_offered), "unknown option: --conf");
}

TEST(AppCommonTest, ParseArgumentsReportsAMissingValue) {
  Args common{"prog", "model.onnx", "a.jpg", "--imgsz"};
  Args extra{"prog", "model.onnx", "a.jpg", "--conf"};
  const std::vector<app::Option> options{{"--conf", [](const std::string&) {}}};
  EXPECT_EQ(ParseError(common), "option --imgsz needs a value");
  EXPECT_EQ(ParseError(extra, options), "option --conf needs a value");
}

TEST(AppCommonTest, ParseArgumentsRequiresTheModelPath) {
  Args args{"prog", "--imgsz", "320"};
  EXPECT_EQ(ParseError(args, {}), "onnx_model_path is required");
}

TEST(AppCommonTest, ParseArgumentsRejectsABadImgSize) {
  for (const char* text : {"0", "-1", "abc", "12x", "2147483648"}) {
    Args args{"prog", "model.onnx", "--imgsz", text};
    const std::string message = ParseError(args, {});
    EXPECT_EQ(message,
              std::string("invalid value for --imgsz: ") + text + " (expected an integer >= 1)");
  }
}

TEST(AppCommonTest, ParseArgumentsRejectsASaveDirThatIsAFile) {
  Args args{"prog", "model.onnx", "--save-dir", TEST_ASSET};
  EXPECT_EQ(ParseError(args, {}), std::string("--save-dir is not a directory: ") + TEST_ASSET);
}

TEST(AppCommonTest, ParseArgumentsHandsExtraOptionsToTheirHandlers) {
  Args args{"prog", "model.onnx", "a.jpg", "--conf", "0.5", "--imgsz", "640", "--iou", "0.3"};
  std::vector<std::string> seen;
  const app::Option options[] = {
      {"--conf", [&seen](const std::string& value) { seen.push_back("--conf=" + value); }},
      {"--iou", [&seen](const std::string& value) { seen.push_back("--iou=" + value); }},
  };
  const app::CommandLine command_line =
      app::ParseArguments(args.argc(), args.argv.data(), 640, options);
  EXPECT_EQ(seen, (std::vector<std::string>{"--conf=0.5", "--iou=0.3"}));
  EXPECT_EQ(command_line.img_size, 640);
  EXPECT_EQ(command_line.image_paths, (std::vector<std::string>{"a.jpg"}));
}

TEST(AppCommonTest, ParseArgumentsAppliesARepeatedExtraOptionInOrder) {
  Args args{"prog", "model.onnx", "a.jpg", "--conf", "0.5", "--conf", "0.3"};
  std::vector<std::string> seen;
  const app::Option options[] = {
      {"--conf", [&seen](const std::string& value) { seen.push_back(value); }},
  };
  (void)app::ParseArguments(args.argc(), args.argv.data(), 224, options);
  EXPECT_EQ(seen, (std::vector<std::string>{"0.5", "0.3"}));
}

TEST(AppCommonTest, ParseIntAcceptsOneAndRejectsTheRest) {
  EXPECT_EQ(app::ParseInt("1", "--imgsz"), 1);
  EXPECT_EQ(app::ParseInt("640", "--imgsz"), 640);
  for (const char* text : {"0", "-1", "abc", "12x", ""}) {
    const std::string message = CatchRuntimeError([&] { (void)app::ParseInt(text, "--imgsz"); });
    EXPECT_EQ(message,
              std::string("invalid value for --imgsz: ") + text + " (expected an integer >= 1)");
  }
}

TEST(AppCommonTest, ParseThresholdAcceptsZeroAndOne) {
  EXPECT_FLOAT_EQ(app::ParseThreshold("0", "--conf"), 0.0f);
  EXPECT_FLOAT_EQ(app::ParseThreshold("1", "--conf"), 1.0f);
  EXPECT_FLOAT_EQ(app::ParseThreshold("0.25", "--conf"), 0.25f);
}

TEST(AppCommonTest, ParseThresholdRejectsValuesOutsideZeroToOne) {
  for (const char* text : {"-0.1", "1.5", "abc", "0.5x", "nan", ""}) {
    const std::string message =
        CatchRuntimeError([&] { (void)app::ParseThreshold(text, "--conf"); });
    EXPECT_EQ(message, std::string("invalid value for --conf: ") + text +
                           " (expected a number between 0 and 1)")
        << text;
  }
}

TEST(AppCommonTest, LoadImageReadsTheTestAsset) {
  const cv::Mat image = app::LoadImage(TEST_ASSET);
  EXPECT_FALSE(image.empty());
  EXPECT_EQ(image.channels(), 3);
  EXPECT_EQ(image.type(), CV_8UC3);
}

TEST(AppCommonTest, LoadImageThrowsOnAMissingFile) {
  const std::string message = CatchRuntimeError([] { (void)app::LoadImage("/nonexistent/x.jpg"); });
  EXPECT_EQ(message, "Failed to read image: /nonexistent/x.jpg");
}

TEST(AppCommonTest, SaveAnnotatedKeepsAnExistingFile) {
  const std::filesystem::path file = std::filesystem::path(TEST_ASSET);
  bool annotate_called = false;
  const std::string note =
      app::SaveAnnotated(file.parent_path(), file.string(), [&annotate_called] {
        annotate_called = true;
        return cv::Mat(4, 4, CV_8UC3, cv::Scalar(0, 0, 0));
      });
  EXPECT_FALSE(annotate_called);
  EXPECT_EQ(note, "warn: already exists, not overwritten: " + file.string());
}

TEST(AppCommonTest, RunBatchRunsEverySubmittedPath) {
  const std::vector<std::string> paths{"a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"};
  std::vector<std::string> seen;
  const app::BatchStats stats = app::RunBatch<std::string>(
      paths, [](const std::string& path) { return path; },
      [&seen](std::string path) { seen.push_back(path); });
  std::sort(seen.begin(), seen.end());
  EXPECT_EQ(seen, paths);
  EXPECT_EQ(stats.submitted, paths.size());
  EXPECT_EQ(stats.done, paths.size());
  EXPECT_GE(stats.elapsed_ms, 0.0);
}

TEST(AppCommonTest, RunBatchSkipsFramesThatFailToLoad) {
  const std::vector<std::string> paths{"a.jpg", "bad.jpg", "b.jpg", "worse.jpg"};
  const auto load = [](const std::string& path) -> std::string {
    if (path == "bad.jpg" || path == "worse.jpg") {
      throw std::runtime_error("decode failed: " + path);
    }
    return path;
  };
  std::vector<std::string> seen;
  const app::BatchStats stats =
      app::RunBatch<std::string>(paths, load, [&seen](std::string path) { seen.push_back(path); });
  std::sort(seen.begin(), seen.end());
  EXPECT_EQ(seen, (std::vector<std::string>{"a.jpg", "b.jpg"}));
  EXPECT_EQ(stats.submitted, 4u);
  EXPECT_EQ(stats.done, 2u);
}

TEST(AppCommonTest, RunBatchRethrowsAConsumerError) {
  const std::vector<std::string> paths{"a.jpg", "b.jpg"};
  EXPECT_THROW(app::RunBatch<int>(
                   paths, [](const std::string&) { return 1; },
                   [](int) { throw std::invalid_argument("consumer failed"); }),
               std::invalid_argument);
}

TEST(AppCommonTest, RequireImageInputThrowsBeforeTheModelIsLoaded) {
  deploy::ModelDeploy model;
  const std::string message = CatchRuntimeError([&] { (void)app::RequireImageInput(model); });
  EXPECT_NE(message.find("engine is not built yet"), std::string::npos);
}

}
