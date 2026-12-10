#include "core/PipeConsumer.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace {

bool WaitFor(const std::function<bool()>& pred) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!pred() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return pred();
}

class PrefilledQueue {
 public:
  explicit PrefilledQueue(std::vector<int> items) : m_items(std::move(items)) {}

  std::optional<int> Pop() {
    std::lock_guard<std::mutex> lk(m_mu);
    if (m_items.empty()) {
      return std::nullopt;
    }
    const int v = m_items.front();
    m_items.erase(m_items.begin());
    return v;
  }

  bool IsClosed() const { return m_is_closed.load(); }

  void Close() { m_is_closed = true; }

 private:
  std::vector<int> m_items;
  std::mutex m_mu;
  std::atomic<bool> m_is_closed{false};
};

TEST(PipeConsumerTest, ReceivesItemsPushedBeforeStart) {
  deploy::BoundedQueue<int> pipe(8);
  for (int i = 1; i <= 5; ++i) {
    pipe.Push(i);
  }
  pipe.Close();
  std::vector<int> received;
  {
    deploy::PipeConsumer<int> consumer(pipe, [&](int v) { received.push_back(v); });
    consumer.WaitStop();
  }
  std::vector<int> expect{1, 2, 3, 4, 5};
  EXPECT_EQ(received, expect);
}

TEST(PipeConsumerTest, ProcessesItemsUntilClose) {
  deploy::BoundedQueue<int> pipe(2);
  std::atomic<int> received{0};
  {
    deploy::PipeConsumer<int> consumer(pipe, [&](int) { ++received; });
    for (int i = 0; i < 100; ++i) {
      EXPECT_TRUE(pipe.Push(i));
    }
    pipe.Close();
    consumer.WaitStop();
  }
  EXPECT_EQ(received.load(), 100);
}

TEST(PipeConsumerTest, WaitStopClosesOpenPipe) {
  deploy::BoundedQueue<int> pipe(4);
  std::atomic<int> received{0};
  deploy::PipeConsumer<int> consumer(pipe, [&](int) { ++received; });
  EXPECT_FALSE(pipe.IsClosed());
  consumer.WaitStop();
  EXPECT_TRUE(pipe.IsClosed());
  EXPECT_EQ(received.load(), 0);
}

TEST(PipeConsumerTest, WaitStopIsIdempotent) {
  deploy::BoundedQueue<int> pipe(4);
  std::atomic<int> received{0};
  deploy::PipeConsumer<int> consumer(pipe, [&](int) { ++received; });
  consumer.WaitStop();
  EXPECT_NO_THROW(consumer.WaitStop());
  EXPECT_TRUE(pipe.IsClosed());
  EXPECT_EQ(received.load(), 0);
}

TEST(PipeConsumerTest, HandlerExceptionRethrownByWaitStop) {
  deploy::BoundedQueue<int> pipe(4);
  pipe.Push(1);
  pipe.Close();
  std::atomic<int> received{0};
  deploy::PipeConsumer<int> consumer(pipe, [&](int) {
    ++received;
    throw std::runtime_error("boom");
  });
  EXPECT_THROW(consumer.WaitStop(), std::runtime_error);
  EXPECT_EQ(received.load(), 1);
  EXPECT_NO_THROW(consumer.WaitStop());
}

TEST(PipeConsumerTest, HandlerExceptionKeepsType) {
  deploy::BoundedQueue<int> pipe(4);
  pipe.Push(1);
  pipe.Close();
  deploy::PipeConsumer<int> consumer(pipe, [](int) { throw std::invalid_argument("bad"); });
  EXPECT_THROW(consumer.WaitStop(), std::invalid_argument);
}

TEST(PipeConsumerTest, HandlerExceptionClosesPipe) {
  deploy::BoundedQueue<int> pipe(4);
  pipe.Push(1);
  std::atomic<int> received{0};
  deploy::PipeConsumer<int> consumer(pipe, [&](int) {
    ++received;
    throw std::runtime_error("boom");
  });
  EXPECT_TRUE(WaitFor([&pipe] { return pipe.IsClosed(); }));
  EXPECT_EQ(received.load(), 1);
  EXPECT_THROW(consumer.WaitStop(), std::runtime_error);
}

TEST(PipeConsumerTest, HandlerStopsAtFirstError) {
  deploy::BoundedQueue<int> pipe(8);
  for (int i = 1; i <= 5; ++i) {
    pipe.Push(i);
  }
  pipe.Close();
  std::atomic<int> received{0};
  deploy::PipeConsumer<int> consumer(pipe, [&](int v) {
    ++received;
    if (v == 2) {
      throw std::runtime_error("boom");
    }
  });
  EXPECT_THROW(consumer.WaitStop(), std::runtime_error);
  EXPECT_EQ(received.load(), 2);
  EXPECT_EQ(pipe.Pop().value_or(-1), 3);
}

TEST(PipeConsumerTest, DestructorJoinsAndReportsDiscardedError) {
  deploy::BoundedQueue<int> pipe(4);
  pipe.Push(1);
  pipe.Close();
  std::ostringstream captured;
  auto* old_buf = std::cerr.rdbuf(captured.rdbuf());
  {
    deploy::PipeConsumer<int> consumer(pipe, [](int) { throw std::runtime_error("boom"); });
  }
  std::cerr.rdbuf(old_buf);
  EXPECT_NE(captured.str().find("discarded"), std::string::npos);
}

TEST(PipeConsumerTest, DestructorUnblocksWaitingPop) {
  deploy::BoundedQueue<int> pipe(4);
  std::atomic<int> received{0};
  {
    deploy::PipeConsumer<int> consumer(pipe, [&](int) { ++received; });
  }
  EXPECT_TRUE(pipe.IsClosed());
  EXPECT_EQ(received.load(), 0);
}

TEST(PipeConsumerTest, CustomQueueTypeIsAccepted) {
  PrefilledQueue pipe({1, 2, 3});
  std::vector<int> received;
  {
    deploy::PipeConsumer<int, PrefilledQueue> consumer(pipe, [&](int v) { received.push_back(v); });
    consumer.WaitStop();
  }
  std::vector<int> expect{1, 2, 3};
  EXPECT_EQ(received, expect);
  EXPECT_TRUE(pipe.IsClosed());
}

}
