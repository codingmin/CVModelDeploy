#include "common/Logger.h"

#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

class YieldStringBuf : public std::stringbuf {
 public:
  std::string Str() const {
    const std::lock_guard<std::recursive_mutex> lock(mu_);
    return str();
  }

 protected:
  std::streamsize xsputn(const char* s, const std::streamsize n) override {
    std::this_thread::yield();
    const std::lock_guard<std::recursive_mutex> lock(mu_);
    return std::stringbuf::xsputn(s, n);
  }

  int_type overflow(const int_type c) override {
    std::this_thread::yield();
    const std::lock_guard<std::recursive_mutex> lock(mu_);
    return std::stringbuf::overflow(c);
  }

 private:
  mutable std::recursive_mutex mu_;
};

std::string CaptureLog(void (*emit)(MyLogger&)) {
  MyLogger logger;
  std::ostringstream captured;
  auto* old_buf = std::cout.rdbuf(captured.rdbuf());
  emit(logger);
  std::cout.rdbuf(old_buf);
  return captured.str();
}

struct LineStats {
  size_t line_count = 0;
  std::vector<int> seen;
};

bool ParseInt(const std::string& text, int& value) {
  if (text.empty()) {
    return false;
  }
  for (const char c : text) {
    if (c < '0' || c > '9') {
      return false;
    }
  }
  value = std::stoi(text);
  return true;
}

void CheckLines(const std::string& text, const std::string& prefix, const std::string& sep,
                const int id_count, LineStats& stats) {
  stats.seen.assign(id_count, 0);
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    ASSERT_GT(line.size(), prefix.size()) << line;
    ASSERT_EQ(line.compare(0, prefix.size(), prefix), 0) << line;
    const size_t sep_pos = line.find(sep);
    ASSERT_NE(sep_pos, std::string::npos) << line;
    ASSERT_GT(sep_pos, prefix.size()) << line;
    int id = 0;
    int seq = 0;
    ASSERT_TRUE(ParseInt(line.substr(prefix.size(), sep_pos - prefix.size()), id)) << line;
    ASSERT_TRUE(ParseInt(line.substr(sep_pos + sep.size()), seq)) << line;
    ASSERT_LT(id, id_count) << line;
    EXPECT_EQ(seq, stats.seen[id]) << line;
    ++stats.seen[id];
    ++stats.line_count;
  }
}

TEST(LoggerTest, InfoAndVerboseAreFiltered) {
  const std::string out = CaptureLog([](MyLogger& logger) {
    logger.log(nvinfer1::ILogger::Severity::kINFO, "info message");
    logger.log(nvinfer1::ILogger::Severity::kVERBOSE, "verbose message");
  });
  EXPECT_EQ(out, "");
}

TEST(LoggerTest, WarningAndErrorCarrySeverityTag) {
  const std::string out = CaptureLog([](MyLogger& logger) {
    logger.log(nvinfer1::ILogger::Severity::kWARNING, "warn message");
    logger.log(nvinfer1::ILogger::Severity::kERROR, "error message");
    logger.log(nvinfer1::ILogger::Severity::kINTERNAL_ERROR, "fatal message");
  });
  EXPECT_EQ(out,
            "[MyLogger][WARNING] warn message\n"
            "[MyLogger][ERROR] error message\n"
            "[MyLogger][INTERNAL_ERROR] fatal message\n");
}

TEST(LoggerTest, ConcurrentLogLinesAreIntact) {
  constexpr int kThreads = 8;
  constexpr int kPerThread = 200;
  YieldStringBuf captured;
  auto* old_buf = std::cout.rdbuf(&captured);
  {
    MyLogger logger;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&logger, t] {
        for (int i = 0; i < kPerThread; ++i) {
          const std::string msg = "thread " + std::to_string(t) + " msg " + std::to_string(i);
          logger.log(nvinfer1::ILogger::Severity::kWARNING, msg.c_str());
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
  }
  std::cout.rdbuf(old_buf);

  LineStats stats;
  CheckLines(captured.Str(), "[MyLogger][WARNING] thread ", " msg ", kThreads, stats);
  EXPECT_EQ(stats.line_count, static_cast<size_t>(kThreads) * kPerThread);
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(stats.seen[t], kPerThread);
  }
}

TEST(LoggerTest, ConcurrentLogAcrossInstancesIsIntact) {
  constexpr int kInstances = 4;
  constexpr int kPerInstance = 200;
  YieldStringBuf captured;
  auto* old_buf = std::cout.rdbuf(&captured);
  {
    std::vector<MyLogger> loggers(kInstances);
    std::vector<std::thread> threads;
    for (int t = 0; t < kInstances; ++t) {
      threads.emplace_back([&loggers, t] {
        for (int i = 0; i < kPerInstance; ++i) {
          const std::string msg = "instance " + std::to_string(t) + " line " + std::to_string(i);
          loggers[t].log(nvinfer1::ILogger::Severity::kERROR, msg.c_str());
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
  }
  std::cout.rdbuf(old_buf);

  LineStats stats;
  CheckLines(captured.Str(), "[MyLogger][ERROR] instance ", " line ", kInstances, stats);
  EXPECT_EQ(stats.line_count, static_cast<size_t>(kInstances) * kPerInstance);
  for (int t = 0; t < kInstances; ++t) {
    EXPECT_EQ(stats.seen[t], kPerInstance);
  }
}

}
