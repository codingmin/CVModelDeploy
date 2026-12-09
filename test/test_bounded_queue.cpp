#include "core/BoundedQueue.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "core_template_definitions.h"

namespace {

int PopValue(deploy::BoundedQueue<int>& q) {
  const std::optional<int> v = q.Pop();
  EXPECT_TRUE(v.has_value());
  return v.value_or(-1);
}

TEST(BoundedQueueTest, PushPopIsFifo) {
  deploy::BoundedQueue<int> q(8);
  q.Push(1);
  q.Push(2);
  q.Push(3);
  EXPECT_EQ(PopValue(q), 1);
  EXPECT_EQ(PopValue(q), 2);
  EXPECT_EQ(PopValue(q), 3);
}

TEST(BoundedQueueTest, PopOnEmptyAfterCloseReturnsNullopt) {
  deploy::BoundedQueue<int> q(4);
  q.Close();
  EXPECT_FALSE(q.Pop().has_value());
  EXPECT_TRUE(q.IsClosed());
}

TEST(BoundedQueueTest, CloseUnblocksWaitingPop) {
  deploy::BoundedQueue<int> q(4);
  std::thread waiter([&q] { q.Pop(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  q.Close();
  waiter.join();
  SUCCEED();
}

TEST(BoundedQueueTest, PushBlocksWhenFullThenUnblocksAfterPop) {
  deploy::BoundedQueue<int> q(2);
  q.Push(1);
  q.Push(2);
  std::atomic<int> pushed{0};
  std::thread producer([&] {
    q.Push(3);
    pushed = 3;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(pushed.load(), 0);
  EXPECT_EQ(q.Pop(), 1);
  producer.join();
  EXPECT_EQ(pushed.load(), 3);
  EXPECT_EQ(q.Pop(), 2);
  EXPECT_EQ(q.Pop(), 3);
}

TEST(BoundedQueueTest, CloseUnblocksWaitingPush) {
  deploy::BoundedQueue<int> q(1);
  q.Push(1);
  std::atomic<bool> push_returned{false};
  std::thread producer([&] {
    const bool pushed = q.Push(2);
    EXPECT_FALSE(pushed);
    push_returned = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_FALSE(push_returned.load());
  q.Close();
  producer.join();
  EXPECT_TRUE(push_returned.load());
}

TEST(BoundedQueueTest, PushReturnsFalseAfterClose) {
  deploy::BoundedQueue<int> q(4);
  EXPECT_TRUE(q.Push(1));
  q.Close();
  EXPECT_FALSE(q.Push(2));
  EXPECT_EQ(PopValue(q), 1);
}

TEST(BoundedQueueTest, CloseDrainsItemsPushedBeforeClose) {
  deploy::BoundedQueue<int> q(4);
  q.Push(1);
  q.Push(2);
  q.Close();
  EXPECT_EQ(PopValue(q), 1);
  EXPECT_EQ(PopValue(q), 2);
  EXPECT_FALSE(q.Pop().has_value());
}

TEST(BoundedQueueTest, CloseIsIdempotent) {
  deploy::BoundedQueue<int> q(4);
  q.Close();
  q.Close();
  EXPECT_TRUE(q.IsClosed());
  EXPECT_FALSE(q.Pop().has_value());
}

TEST(BoundedQueueTest, ZeroCapacityThrows) {
  EXPECT_THROW(deploy::BoundedQueue<int> q(0), std::invalid_argument);
}

TEST(BoundedQueueTest, MultiProducerMultiConsumerNoLoss) {
  constexpr int kProducers = 4, kConsumers = 4, kPerProducer = 500;
  deploy::BoundedQueue<int> q(16);
  std::vector<std::thread> producers, consumers;
  std::mutex mu;
  std::multiset<int> consumed;

  for (int c = 0; c < kConsumers; ++c)
    consumers.emplace_back([&] {
      while (std::optional<int> v = q.Pop()) {
        std::lock_guard<std::mutex> lk(mu);
        consumed.insert(*v);
      }
    });
  for (int p = 0; p < kProducers; ++p)
    producers.emplace_back([&q, p] {
      for (int i = 0; i < kPerProducer; ++i) q.Push(p * kPerProducer + i);
    });
  for (auto& t : producers) t.join();
  q.Close();
  for (auto& t : consumers) t.join();

  ASSERT_EQ(static_cast<int>(consumed.size()), kProducers * kPerProducer);
  std::vector<int> expect;
  for (int v = 0; v < kProducers * kPerProducer; ++v) expect.push_back(v);
  EXPECT_TRUE(std::equal(expect.begin(), expect.end(), consumed.begin()));
}

}
