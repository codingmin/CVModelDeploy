#include "app/AppCommon.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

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

void Touch(const std::filesystem::path& path) {
  std::ofstream out(path);
  out << 'x';
}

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

struct FakeFrame : deploy::FrameBase {
  std::string source_id;
  std::string payload;
};

struct FakeResult : deploy::ResultBase {
  std::string source_id;
  std::string text;

  std::string Format() const override { return source_id + " -> " + text; }
};

class FakeModel final : public deploy::IModel {
 public:
  std::function<std::unique_ptr<deploy::FrameBase>(const deploy::ImageInput&)> on_prepare;
  std::function<std::unique_ptr<deploy::ResultBase>(deploy::FrameBase&)> on_run;
  mutable std::atomic<int> prepare_calls{0};
  std::atomic<int> run_calls{0};

  std::unique_ptr<deploy::FrameBase> PrepareFrame(const deploy::ImageInput& input) const override {
    ++prepare_calls;
    if (on_prepare) {
      return on_prepare(input);
    }
    if (input.image.data == nullptr || input.image.width <= 0 || input.image.height <= 0 ||
        input.image.channels != 3 || input.image.format != deploy::PixelFormat::kBGR8) {
      throw std::invalid_argument("invalid image view");
    }
    auto frame = std::make_unique<FakeFrame>();
    frame->source_id = input.source_id;
    frame->payload = std::to_string(input.image.width) + "x" + std::to_string(input.image.height);
    return frame;
  }

  std::unique_ptr<deploy::ResultBase> RunFrame(deploy::FrameBase& frame) override {
    ++run_calls;
    if (on_run) {
      return on_run(frame);
    }
    auto* typed = dynamic_cast<FakeFrame*>(&frame);
    if (typed == nullptr) {
      throw std::invalid_argument("unexpected frame type");
    }
    auto result = std::make_unique<FakeResult>();
    result->source_id = typed->source_id;
    result->text = typed->payload;
    return result;
  }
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

TEST(AppCommonTest, ParseArgumentsExpandsADirectoryToItsSortedImageFiles) {
  TempDir dir("expand_dir");
  std::filesystem::create_directories(dir.path() / "sub");
  for (const char* name : {"b.PNG", "a.jpg", "c.txt", "d.jpeg", "sub/e.jpg"}) {
    Touch(dir.path() / name);
  }
  Args args{"prog", "model.onnx", dir.path().string()};
  const app::CommandLine command_line = app::ParseArguments(args.argc(), args.argv.data(), 224, {});
  EXPECT_EQ(command_line.image_paths, (std::vector<std::string>{(dir.path() / "a.jpg").string(),
                                                                (dir.path() / "b.PNG").string(),
                                                                (dir.path() / "d.jpeg").string()}));
}

TEST(AppCommonTest, ParseArgumentsKeepsFilesAndExpandsDirectoriesInOrder) {
  TempDir dir("expand_mixed");
  for (const char* name : {"a.jpg", "b.jpg"}) {
    Touch(dir.path() / name);
  }
  Args args{"prog", "model.onnx", "x.jpg", dir.path().string(), "y.png"};
  const app::CommandLine command_line = app::ParseArguments(args.argc(), args.argv.data(), 224, {});
  EXPECT_EQ(command_line.image_paths,
            (std::vector<std::string>{"x.jpg", (dir.path() / "a.jpg").string(),
                                      (dir.path() / "b.jpg").string(), "y.png"}));
}

TEST(AppCommonTest, ParseArgumentsRejectsADirectoryWithoutImages) {
  TempDir dir("expand_empty");
  Touch(dir.path() / "notes.txt");
  Args args{"prog", "model.onnx", dir.path().string()};
  EXPECT_EQ(ParseError(args, {}), "no images found in directory: " + dir.path().string());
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

TEST(AppCommonTest, ParseArgumentsAppliesValuelessFlagsAnywhere) {
  int calls = 0;
  const app::Flag flags[] = {{"--fp16", [&calls] { ++calls; }}};
  Args args{"prog", "--fp16", "model.onnx", "a.jpg", "--fp16"};
  const app::CommandLine command_line =
      app::ParseArguments(args.argc(), args.argv.data(), 640, {}, flags);
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(command_line.model_path, "model.onnx");
  EXPECT_EQ(command_line.image_paths, (std::vector<std::string>{"a.jpg"}));
  EXPECT_EQ(command_line.img_size, 640);

  Args unknown{"prog", "model.onnx", "--fp16"};
  EXPECT_EQ(ParseError(unknown), "unknown option: --fp16");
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

TEST(AppCommonTest, RunSinglePreparesRunsAndReturnsFormattedResult) {
  FakeModel model;
  const std::unique_ptr<deploy::ResultBase> result = app::RunSingle(model, YOLO_TEST_ASSET);
  ASSERT_NE(result, nullptr);
  auto* typed = dynamic_cast<FakeResult*>(result.get());
  ASSERT_NE(typed, nullptr);
  EXPECT_EQ(typed->source_id, YOLO_TEST_ASSET);
  EXPECT_EQ(result->Format(), std::string(YOLO_TEST_ASSET) + " -> 810x1080");
  EXPECT_EQ(model.prepare_calls.load(), 1);
  EXPECT_EQ(model.run_calls.load(), 1);
}

TEST(AppCommonTest, RunSingleThrowsOnMissingImage) {
  FakeModel model;
  EXPECT_EQ(CatchRuntimeError([&] { (void)app::RunSingle(model, "/nonexistent/x.jpg"); }),
            "Failed to read image: /nonexistent/x.jpg");
  EXPECT_EQ(model.prepare_calls.load(), 0);
  EXPECT_EQ(model.run_calls.load(), 0);
}

TEST(AppCommonTest, RunSingleThrowsWhenPrepareFrameOrRunFrameReturnsNull) {
  FakeModel null_prepare;
  null_prepare.on_prepare = [](const deploy::ImageInput&) { return nullptr; };
  EXPECT_EQ(CatchRuntimeError([&] { (void)app::RunSingle(null_prepare, TEST_ASSET); }),
            std::string("PrepareFrame returned null: ") + TEST_ASSET);

  FakeModel null_run;
  null_run.on_run = [](deploy::FrameBase&) { return nullptr; };
  EXPECT_EQ(CatchRuntimeError([&] { (void)app::RunSingle(null_run, YOLO_TEST_ASSET); }),
            std::string("RunFrame returned null: ") + YOLO_TEST_ASSET);
}

TEST(AppCommonTest, RunSinglePropagatesPrepareFrameException) {
  FakeModel model;
  model.on_prepare = [](const deploy::ImageInput& input) -> std::unique_ptr<deploy::FrameBase> {
    throw std::runtime_error("prepare failed: " + input.source_id);
  };
  EXPECT_EQ(CatchRuntimeError([&] { (void)app::RunSingle(model, TEST_ASSET); }),
            std::string("prepare failed: ") + TEST_ASSET);
  EXPECT_EQ(model.run_calls.load(), 0);
}

TEST(AppCommonTest, RunBatchRunsEverySubmittedPathAndClearsOldResults) {
  FakeModel model;
  const std::vector<std::string> paths{TEST_ASSET, YOLO_TEST_ASSET, TEST_ASSET, YOLO_TEST_ASSET,
                                       TEST_ASSET};
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  results.push_back(std::make_unique<FakeResult>());

  const app::BatchStats stats = app::RunBatch(model, paths, results);
  ASSERT_EQ(results.size(), paths.size());
  std::vector<std::string> seen;
  for (const std::unique_ptr<deploy::ResultBase>& item : results) {
    auto* typed = dynamic_cast<FakeResult*>(item.get());
    ASSERT_NE(typed, nullptr);
    seen.push_back(typed->source_id);
  }
  std::vector<std::string> expected = paths;
  std::sort(seen.begin(), seen.end());
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(seen, expected);
  EXPECT_EQ(stats.submitted, paths.size());
  EXPECT_EQ(stats.done, paths.size());
  EXPECT_GE(stats.elapsed_ms, 0.0);
}

TEST(AppCommonTest, RunBatchHandlesEmptyInputList) {
  FakeModel model;
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  results.push_back(std::make_unique<FakeResult>());

  const app::BatchStats stats = app::RunBatch(model, {}, results);
  EXPECT_TRUE(results.empty());
  EXPECT_EQ(stats.submitted, 0u);
  EXPECT_EQ(stats.done, 0u);
  EXPECT_EQ(model.prepare_calls.load(), 0);
  EXPECT_EQ(model.run_calls.load(), 0);
}

TEST(AppCommonTest, RunBatchSkipsUndecodableFiles) {
  FakeModel model;
  const std::vector<std::string> paths{TEST_ASSET, "/nonexistent/bad.jpg", YOLO_TEST_ASSET,
                                       "/nonexistent/worse.jpg"};
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  const app::BatchStats stats = app::RunBatch(model, paths, results);
  std::vector<std::string> seen;
  for (const std::unique_ptr<deploy::ResultBase>& item : results) {
    auto* typed = dynamic_cast<FakeResult*>(item.get());
    ASSERT_NE(typed, nullptr);
    seen.push_back(typed->source_id);
  }
  std::vector<std::string> expected{TEST_ASSET, YOLO_TEST_ASSET};
  std::sort(seen.begin(), seen.end());
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(seen, expected);
  EXPECT_EQ(model.prepare_calls.load(), 2);
  EXPECT_EQ(stats.submitted, 4u);
  EXPECT_EQ(stats.done, 2u);
}

TEST(AppCommonTest, RunBatchRethrowsPrepareFrameAndConsumerErrors) {
  FakeModel bad_prepare;
  bad_prepare.on_prepare = [](const deploy::ImageInput&) -> std::unique_ptr<deploy::FrameBase> {
    throw std::invalid_argument("prepare failed");
  };
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  EXPECT_THROW((void)app::RunBatch(bad_prepare, {TEST_ASSET, YOLO_TEST_ASSET}, results),
               std::invalid_argument);

  FakeModel bad_consumer;
  bad_consumer.on_run = [](deploy::FrameBase&) -> std::unique_ptr<deploy::ResultBase> {
    throw std::invalid_argument("consumer failed");
  };
  EXPECT_THROW((void)app::RunBatch(bad_consumer, {TEST_ASSET, YOLO_TEST_ASSET}, results),
               std::invalid_argument);
}

TEST(AppCommonTest, RunBatchRethrowsWhenPrepareOrRunReturnsNull) {
  FakeModel null_prepare;
  null_prepare.on_prepare = [](const deploy::ImageInput&) { return nullptr; };
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  EXPECT_EQ(
      CatchRuntimeError([&] { (void)app::RunBatch(null_prepare, {TEST_ASSET}, results, 1, 4); }),
      std::string("PrepareFrame returned null: ") + TEST_ASSET);

  FakeModel null_run;
  null_run.on_run = [](deploy::FrameBase&) { return nullptr; };
  EXPECT_EQ(
      CatchRuntimeError([&] { (void)app::RunBatch(null_run, {YOLO_TEST_ASSET}, results, 1, 4); }),
      "RunFrame returned null");
}

TEST(AppCommonTest, RunBatchRejectsInvalidWorkersOrQueueCap) {
  FakeModel model;
  std::vector<std::unique_ptr<deploy::ResultBase>> results;
  EXPECT_THROW((void)app::RunBatch(model, {TEST_ASSET}, results, 0, 4), std::invalid_argument);
  EXPECT_THROW((void)app::RunBatch(model, {TEST_ASSET}, results, -2, 4), std::invalid_argument);
  EXPECT_THROW((void)app::RunBatch(model, {TEST_ASSET}, results, 1, 0), std::invalid_argument);
}

template <class Action>
std::string CaptureStdout(Action&& action) {
  std::ostringstream captured;
  std::streambuf* saved = std::cout.rdbuf(captured.rdbuf());
  struct Restore {
    std::streambuf* buf;
    ~Restore() { std::cout.rdbuf(buf); }
  } restore{saved};
  action();
  return captured.str();
}

TEST(AppCommonTest, RunModelDispatchesEmptySingleAndBatch) {
  FakeModel empty_model;
  const std::string empty_out = CaptureStdout([&] { app::RunModel(empty_model, {}); });
  EXPECT_EQ(empty_model.prepare_calls.load(), 0);
  EXPECT_EQ(empty_model.run_calls.load(), 0);
  EXPECT_TRUE(empty_out.empty());

  FakeModel single_model;
  const std::string single_out =
      CaptureStdout([&] { app::RunModel(single_model, {YOLO_TEST_ASSET}); });
  EXPECT_EQ(single_model.prepare_calls.load(), 1);
  EXPECT_EQ(single_model.run_calls.load(), 1);
  EXPECT_NE(single_out.find(std::string(YOLO_TEST_ASSET) + " -> 810x1080"), std::string::npos);
  EXPECT_EQ(single_out.find("[Batch]"), std::string::npos);

  FakeModel batch_model;
  const std::string batch_out =
      CaptureStdout([&] { app::RunModel(batch_model, {TEST_ASSET, YOLO_TEST_ASSET, TEST_ASSET}); });
  EXPECT_EQ(batch_model.prepare_calls.load(), 3);
  EXPECT_EQ(batch_model.run_calls.load(), 3);
  EXPECT_NE(batch_out.find("[Batch] 3/3 images"), std::string::npos);
}

}
