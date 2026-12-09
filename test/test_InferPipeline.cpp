#include "core/InferPipeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "core/BoundedQueue.h"
#include "core_template_definitions.h"

namespace {

bool WaitFor(const std::function<bool()>& pred) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!pred() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return pred();
}

std::vector<int> Range(int count) {
  std::vector<int> values;
  for (int i = 0; i < count; ++i) {
    values.push_back(i);
  }
  return values;
}

std::vector<int> Sorted(std::vector<int> values) {
  std::sort(values.begin(), values.end());
  return values;
}

struct IntPipeline {
  deploy::InferPipeline<int, int> pipeline;
  std::vector<int> received;

  void Configure(size_t cap, size_t workers) {
    pipeline.SetPipe(cap);
    pipeline.SetProducer(workers, [](const int& v) -> std::optional<int> { return v; });
    pipeline.SetConsumer([this](int v) { received.push_back(v); });
  }

  void Start(size_t cap = 16, size_t workers = 2) {
    Configure(cap, workers);
    pipeline.Start();
  }
};

class UnboundedQueue {
 public:
  void Push(int v) {
    std::lock_guard<std::mutex> lk(m_mu);
    m_items.push_back(v);
    m_not_empty.notify_one();
  }

  std::optional<int> Pop() {
    std::unique_lock<std::mutex> lk(m_mu);
    m_not_empty.wait(lk, [this] { return m_is_closed || !m_items.empty(); });
    if (m_items.empty()) {
      return std::nullopt;
    }
    const int v = m_items.front();
    m_items.erase(m_items.begin());
    return v;
  }

  void Close() {
    std::lock_guard<std::mutex> lk(m_mu);
    m_is_closed = true;
    m_not_empty.notify_all();
  }

  bool IsClosed() const {
    std::lock_guard<std::mutex> lk(m_mu);
    return m_is_closed;
  }

 private:
  std::vector<int> m_items;
  mutable std::mutex m_mu;
  std::condition_variable m_not_empty;
  bool m_is_closed = false;
};

TEST(InferPipelineTest, ItemsReachConsumer) {
  IntPipeline h;
  h.Start(4, 4);
  for (int v = 0; v < 2000; ++v) {
    h.pipeline.Submit(v);
  }
  h.pipeline.WaitStop();
  EXPECT_EQ(Sorted(h.received), Range(2000));
}

TEST(InferPipelineTest, SingleWorkerKeepsSubmitOrder) {
  IntPipeline h;
  h.Start(8, 1);
  for (int v = 0; v < 100; ++v) {
    h.pipeline.Submit(v);
  }
  h.pipeline.WaitStop();
  EXPECT_EQ(h.received, Range(100));
}

TEST(InferPipelineTest, SlowConsumerAppliesBackpressure) {
  deploy::InferPipeline<int, int> pipeline;
  std::vector<int> received;
  pipeline.SetPipe(2);
  pipeline.SetProducer(4, [](const int& v) -> std::optional<int> { return v; });
  pipeline.SetConsumer([&received](int v) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    received.push_back(v);
  });
  pipeline.Start();
  for (int v = 0; v < 100; ++v) {
    pipeline.Submit(v);
  }
  pipeline.WaitStop();
  EXPECT_EQ(Sorted(received), Range(100));
}

TEST(InferPipelineTest, NulloptItemIsSkipped) {
  deploy::InferPipeline<int, int> pipeline;
  std::vector<int> received;
  pipeline.SetPipe(16);
  pipeline.SetProducer(2, [](const int& v) -> std::optional<int> {
    if (v % 2 == 0) {
      return std::nullopt;
    }
    return v;
  });
  pipeline.SetConsumer([&received](int v) { received.push_back(v); });
  pipeline.Start();
  for (int v = 0; v < 200; ++v) {
    pipeline.Submit(v);
  }
  pipeline.WaitStop();
  std::vector<int> expect;
  for (int v = 1; v < 200; v += 2) {
    expect.push_back(v);
  }
  EXPECT_EQ(Sorted(received), expect);
}

TEST(InferPipelineTest, StartRequiresPipeProducerAndConsumer) {
  deploy::InferPipeline<int, int> pipeline;
  std::vector<int> received;
  EXPECT_THROW(pipeline.Start(), std::invalid_argument);
  pipeline.SetPipe(4);
  EXPECT_THROW(pipeline.Start(), std::invalid_argument);
  pipeline.SetProducer(1, [](const int& v) -> std::optional<int> { return v; });
  EXPECT_THROW(pipeline.Start(), std::invalid_argument);
  pipeline.SetConsumer([&received](int v) { received.push_back(v); });
  pipeline.Start();
  pipeline.Submit(1);
  pipeline.WaitStop();
  EXPECT_EQ(received, std::vector<int>{1});
}

TEST(InferPipelineTest, StartTwiceThrows) {
  IntPipeline h;
  h.Start();
  EXPECT_THROW(h.pipeline.Start(), std::logic_error);
  h.pipeline.WaitStop();
}

TEST(InferPipelineTest, SettersRejectedAfterStart) {
  IntPipeline h;
  h.Start();
  EXPECT_THROW(h.pipeline.SetPipe(4), std::logic_error);
  EXPECT_THROW(h.pipeline.SetPipe(std::make_shared<deploy::BoundedQueue<int>>(4)),
               std::logic_error);
  EXPECT_THROW(h.pipeline.SetProducer(1, [](const int& v) -> std::optional<int> { return v; }),
               std::logic_error);
  EXPECT_THROW(h.pipeline.SetConsumer([](int) {}), std::logic_error);
  h.pipeline.WaitStop();
  EXPECT_THROW(h.pipeline.SetConsumer([](int) {}), std::logic_error);
}

TEST(InferPipelineTest, SubmitBeforeStartThrows) {
  deploy::InferPipeline<int, int> pipeline;
  EXPECT_THROW(pipeline.Submit(1), std::logic_error);
}

TEST(InferPipelineTest, SubmitAfterWaitStopThrows) {
  IntPipeline h;
  h.Start();
  h.pipeline.Submit(1);
  h.pipeline.WaitStop();
  EXPECT_THROW(h.pipeline.Submit(2), std::logic_error);
  EXPECT_EQ(h.received, std::vector<int>{1});
}

TEST(InferPipelineTest, WaitStopBeforeStartIsNoOp) {
  IntPipeline h;
  h.pipeline.WaitStop();
  h.Configure(4, 1);
  h.pipeline.Start();
  h.pipeline.Submit(1);
  h.pipeline.WaitStop();
  EXPECT_EQ(h.received, std::vector<int>{1});
}

TEST(InferPipelineTest, WaitStopIsIdempotent) {
  IntPipeline h;
  h.Start();
  h.pipeline.Submit(1);
  h.pipeline.WaitStop();
  h.pipeline.WaitStop();
  EXPECT_EQ(h.received, std::vector<int>{1});
}

TEST(InferPipelineTest, ProducerErrorRethrownAfterConsumerJoined) {
  deploy::InferPipeline<int, int> pipeline;
  std::vector<int> received;
  pipeline.SetPipe(256);
  pipeline.SetProducer(1, [](const int& v) -> std::optional<int> {
    if (v == -1) {
      throw std::runtime_error("make failed");
    }
    return v;
  });
  pipeline.SetConsumer([&received](int v) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    received.push_back(v);
  });
  pipeline.Start();
  for (int v = 0; v < 50; ++v) {
    pipeline.Submit(v);
  }
  pipeline.Submit(-1);
  EXPECT_THROW(pipeline.WaitStop(), std::runtime_error);
  EXPECT_EQ(received, Range(50));
}

TEST(InferPipelineTest, ConsumerErrorRethrownWithOriginalType) {
  deploy::InferPipeline<int, int> pipeline;
  pipeline.SetPipe(4);
  pipeline.SetProducer(1, [](const int& v) -> std::optional<int> { return v; });
  pipeline.SetConsumer([](int) { throw std::invalid_argument("handler failed"); });
  pipeline.Start();
  pipeline.Submit(1);
  EXPECT_THROW(pipeline.WaitStop(), std::invalid_argument);
}

TEST(InferPipelineTest, ProducerErrorWinsWhenBothFail) {
  deploy::InferPipeline<int, int> pipeline;
  pipeline.SetPipe(4);
  pipeline.SetProducer(1, [](const int& v) -> std::optional<int> {
    if (v == -1) {
      throw std::runtime_error("make failed");
    }
    return v;
  });
  pipeline.SetConsumer([](int) { throw std::invalid_argument("handler failed"); });
  pipeline.Start();
  pipeline.Submit(-1);
  pipeline.Submit(1);
  std::ostringstream captured;
  auto* old_buf = std::cerr.rdbuf(captured.rdbuf());
  std::exception_ptr error;
  try {
    pipeline.WaitStop();
  } catch (...) {
    error = std::current_exception();
  }
  std::cerr.rdbuf(old_buf);
  ASSERT_TRUE(error != nullptr);
  try {
    std::rethrow_exception(error);
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "make failed");
  } catch (...) {
    FAIL() << "producer error should be rethrown";
  }
  EXPECT_NE(captured.str().find("handler failed"), std::string::npos);
}

TEST(InferPipelineTest, DestructorAbortsRunningPipeline) {
  std::atomic<bool> started{false};
  std::atomic<bool> finished{false};
  std::atomic<int> received{0};
  {
    deploy::InferPipeline<int, int> pipeline;
    pipeline.SetPipe(4);
    pipeline.SetProducer(1, [&started, &finished](const int& v) -> std::optional<int> {
      started = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      finished = true;
      return v;
    });
    pipeline.SetConsumer([&received](int) { ++received; });
    pipeline.Start();
    pipeline.Submit(1);
    EXPECT_TRUE(WaitFor([&started] { return started.load(); }));
  }
  EXPECT_TRUE(finished.load());
  EXPECT_EQ(received.load(), 0);
}

TEST(InferPipelineTest, FailedStartLeavesPipelineStopped) {
  deploy::InferPipeline<int, int> pipeline;
  pipeline.SetPipe(4);
  pipeline.SetProducer(0, [](const int& v) -> std::optional<int> { return v; });
  pipeline.SetConsumer([](int) {});
  EXPECT_THROW(pipeline.Start(), std::invalid_argument);
  EXPECT_THROW(pipeline.Start(), std::logic_error);
  EXPECT_THROW(pipeline.Submit(1), std::logic_error);
  pipeline.WaitStop();
}

TEST(InferPipelineTest, ZeroCapacityPipeRejected) {
  deploy::InferPipeline<int, int> pipeline;
  EXPECT_THROW(pipeline.SetPipe(0), std::invalid_argument);
}

TEST(InferPipelineTest, CustomQueueTypeIsAccepted) {
  auto pipe = std::make_shared<UnboundedQueue>();
  deploy::InferPipeline<int, int, UnboundedQueue> pipeline;
  std::vector<int> received;
  pipeline.SetPipe(pipe);
  pipeline.SetProducer(4, [](const int& v) -> std::optional<int> { return v; });
  pipeline.SetConsumer([&received](int v) { received.push_back(v); });
  pipeline.Start();
  for (int v = 0; v < 200; ++v) {
    pipeline.Submit(v);
  }
  pipeline.WaitStop();
  EXPECT_EQ(Sorted(received), Range(200));
  EXPECT_TRUE(pipe->IsClosed());
}

TEST(InferPipelineTest, MoveOnlyInputIsSupported) {
  deploy::InferPipeline<std::unique_ptr<int>, int> pipeline;
  std::vector<int> received;
  pipeline.SetPipe(4);
  pipeline.SetProducer(1, [](const std::unique_ptr<int>& v) -> std::optional<int> { return *v; });
  pipeline.SetConsumer([&received](int v) { received.push_back(v); });
  pipeline.Start();
  for (int v = 0; v < 5; ++v) {
    pipeline.Submit(std::make_unique<int>(v));
  }
  pipeline.WaitStop();
  EXPECT_EQ(received, Range(5));
}

TEST(InferPipelineTest, MoveOnlyItemIsSupported) {
  deploy::InferPipeline<int, std::unique_ptr<int>> pipeline;
  std::vector<int> received;
  pipeline.SetPipe(4);
  pipeline.SetProducer(1, [](const int& v) -> std::optional<std::unique_ptr<int>> {
    return std::make_unique<int>(v);
  });
  pipeline.SetConsumer([&received](std::unique_ptr<int> item) { received.push_back(*item); });
  pipeline.Start();
  for (int v = 0; v < 5; ++v) {
    pipeline.Submit(v);
  }
  pipeline.WaitStop();
  EXPECT_EQ(received, Range(5));
}

}
