#include "core/PipeProducer.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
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

std::set<int> Drain(deploy::BoundedQueue<int>& pipe) {
  std::set<int> items;
  while (std::optional<int> v = pipe.Pop()) {
    items.insert(*v);
  }
  return items;
}

class RecordingQueue {
 public:
  void Push(int v) {
    std::lock_guard<std::mutex> lk(m_mu);
    m_items.push_back(v);
  }

  bool IsClosed() const { return m_is_closed.load(); }

  void Close() { m_is_closed = true; }

  std::vector<int> Items() const {
    std::lock_guard<std::mutex> lk(m_mu);
    return m_items;
  }

 private:
  std::vector<int> m_items;
  mutable std::mutex m_mu;
  std::atomic<bool> m_is_closed{false};
};

TEST(PipeProducerTest, AllItemsReachPipe) {
  deploy::BoundedQueue<int> pipe(256);
  {
    deploy::PipeProducer<int> producer(pipe, 4);
    for (int i = 0; i < 200; ++i) {
      producer.Submit([i]() -> std::optional<int> { return i; });
    }
    producer.WaitStop();
  }
  const std::set<int> items = Drain(pipe);
  ASSERT_EQ(items.size(), 200u);
  EXPECT_EQ(*items.begin(), 0);
  EXPECT_EQ(*items.rbegin(), 199);
}

TEST(PipeProducerTest, NulloptItemIsSkipped) {
  deploy::BoundedQueue<int> pipe(256);
  {
    deploy::PipeProducer<int> producer(pipe, 4);
    for (int i = 0; i < 20; ++i) {
      producer.Submit([i]() -> std::optional<int> {
        if (i % 2 == 0) {
          return std::nullopt;
        }
        return i;
      });
    }
    producer.WaitStop();
  }
  const std::set<int> items = Drain(pipe);
  ASSERT_EQ(items.size(), 10u);
  EXPECT_EQ(items.count(0), 0u);
  EXPECT_EQ(items.count(1), 1u);
}

TEST(PipeProducerTest, WaitStopClosesPipe) {
  deploy::BoundedQueue<int> pipe(4);
  deploy::PipeProducer<int> producer(pipe, 1);
  EXPECT_FALSE(pipe.IsClosed());
  producer.Submit([]() -> std::optional<int> { return 1; });
  producer.WaitStop();
  EXPECT_TRUE(pipe.IsClosed());
}

TEST(PipeProducerTest, ItemExceptionRethrownByWaitStop) {
  deploy::BoundedQueue<int> pipe(256);
  deploy::PipeProducer<int> producer(pipe, 2);
  producer.Submit([]() -> std::optional<int> { throw std::runtime_error("boom"); });
  EXPECT_THROW(producer.WaitStop(), std::runtime_error);
  EXPECT_TRUE(pipe.IsClosed());
  EXPECT_NO_THROW(producer.WaitStop());
}

TEST(PipeProducerTest, SubmitAfterWaitStopThrows) {
  deploy::BoundedQueue<int> pipe(4);
  deploy::PipeProducer<int> producer(pipe, 1);
  producer.WaitStop();
  EXPECT_THROW(producer.Submit([]() -> std::optional<int> { return 1; }), std::logic_error);
}

TEST(PipeProducerTest, FirstSubmittedFailureIsRethrown) {
  deploy::BoundedQueue<int> pipe(256);
  deploy::PipeProducer<int> producer(pipe, 4);
  producer.Submit([]() -> std::optional<int> { return 0; });
  producer.Submit([]() -> std::optional<int> { throw std::runtime_error("first"); });
  producer.Submit([]() -> std::optional<int> { throw std::runtime_error("second"); });
  try {
    producer.WaitStop();
    FAIL() << "WaitStop should rethrow";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "first");
  }
}

TEST(PipeProducerTest, OtherItemsStillDeliveredWhenOneFails) {
  deploy::BoundedQueue<int> pipe(256);
  deploy::PipeProducer<int> producer(pipe, 4);
  for (int i = 0; i < 50; ++i) {
    producer.Submit([i]() -> std::optional<int> { return i; });
  }
  producer.Submit([]() -> std::optional<int> { throw std::runtime_error("boom"); });
  EXPECT_THROW(producer.WaitStop(), std::runtime_error);
  EXPECT_EQ(Drain(pipe).size(), 50u);
}

TEST(PipeProducerTest, TasksSkippedWhenPipeAlreadyClosed) {
  deploy::BoundedQueue<int> pipe(4);
  pipe.Close();
  std::atomic<int> made{0};
  deploy::PipeProducer<int> producer(pipe, 2);
  for (int i = 0; i < 16; ++i) {
    producer.Submit([&made]() -> std::optional<int> {
      ++made;
      return 1;
    });
  }
  producer.WaitStop();
  EXPECT_EQ(made.load(), 0);
}

TEST(PipeProducerTest, DestructorClosesPipeAndJoinsInFlightTask) {
  deploy::BoundedQueue<int> pipe(4);
  std::atomic<bool> started{false};
  std::atomic<bool> finished{false};
  {
    deploy::PipeProducer<int> producer(pipe, 1);
    producer.Submit([&]() -> std::optional<int> {
      started = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      finished = true;
      return 1;
    });
    EXPECT_TRUE(WaitFor([&] { return started.load(); }));
  }
  EXPECT_TRUE(finished.load());
  EXPECT_TRUE(pipe.IsClosed());
  EXPECT_EQ(Drain(pipe).size(), 0u);
}

TEST(PipeProducerTest, DestructorSkipsQueuedTasks) {
  deploy::BoundedQueue<int> pipe(4);
  std::atomic<bool> started{false};
  std::atomic<int> made{0};
  {
    deploy::PipeProducer<int> producer(pipe, 1);
    producer.Submit([&]() -> std::optional<int> {
      started = true;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      ++made;
      return 1;
    });
    producer.Submit([&made]() -> std::optional<int> {
      ++made;
      return 2;
    });
    EXPECT_TRUE(WaitFor([&] { return started.load(); }));
  }
  EXPECT_EQ(made.load(), 1);
  EXPECT_EQ(Drain(pipe).size(), 0u);
}

TEST(PipeProducerTest, ZeroWorkersThrows) {
  deploy::BoundedQueue<int> pipe(4);
  EXPECT_THROW(deploy::PipeProducer<int> producer(pipe, 0), std::invalid_argument);
}

TEST(PipeProducerTest, CustomQueueTypeIsAccepted) {
  RecordingQueue pipe;
  {
    deploy::PipeProducer<int, RecordingQueue> producer(pipe, 2);
    for (int i = 0; i < 50; ++i) {
      producer.Submit([i]() -> std::optional<int> { return i; });
    }
    producer.WaitStop();
  }
  EXPECT_EQ(pipe.Items().size(), 50u);
  EXPECT_TRUE(pipe.IsClosed());
}

TEST(PipeProducerTest, CustomQueueTypeSkipsTasksAfterClose) {
  RecordingQueue pipe;
  pipe.Close();
  {
    deploy::PipeProducer<int, RecordingQueue> producer(pipe, 2);
    for (int i = 0; i < 16; ++i) {
      producer.Submit([i]() -> std::optional<int> { return i; });
    }
    producer.WaitStop();
  }
  EXPECT_TRUE(pipe.Items().empty());
}

}
