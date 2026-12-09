#include "core/ThreadPool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

TEST(ThreadPoolTest, ConstructWithZeroThreadsThrows) {
  EXPECT_THROW(deploy::ThreadPool pool(0), std::invalid_argument);
  EXPECT_THROW(deploy::ThreadPool pool(33), std::invalid_argument);
}

TEST(ThreadPoolTest, SubmitReturnsFutureWithResult) {
  deploy::ThreadPool pool(2);
  auto fut = pool.Submit([] { return 40 + 2; });
  EXPECT_EQ(fut.get(), 42);
}

TEST(ThreadPoolTest, SubmitWorksWithMaxThreadCount) {
  deploy::ThreadPool pool(32);
  auto fut = pool.Submit([] { return 40 + 2; });
  EXPECT_EQ(fut.get(), 42);
}

TEST(ThreadPoolTest, TaskExceptionPropagatesViaFuture) {
  deploy::ThreadPool pool(2);
  auto fut = pool.Submit([]() -> int { throw std::runtime_error("boom"); });
  EXPECT_THROW(fut.get(), std::runtime_error);
}

TEST(ThreadPoolTest, TasksRunConcurrently) {
  deploy::ThreadPool pool(4);
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::future<void>> futs;
  for (int i = 0; i < 4; ++i)
    futs.push_back(pool.Submit([] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }));
  for (auto& f : futs) f.get();
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(ms, 250.0);
}

TEST(ThreadPoolTest, AllSubmittedTasksExecute) {
  deploy::ThreadPool pool(4);
  std::atomic<int> counter{0};
  std::vector<std::future<void>> futs;
  for (int i = 0; i < 1000; ++i)
    futs.push_back(pool.Submit([&counter] { ++counter; }));
  for (auto& f : futs) f.get();
  EXPECT_EQ(counter.load(), 1000);
}

TEST(ThreadPoolTest, ConcurrentSubmitFromManyThreadsNoLoss) {
  deploy::ThreadPool pool(4);
  constexpr int kProducers = 8;
  constexpr int kPerProducer = 250;
  std::atomic<int> counter{0};
  std::vector<std::vector<std::future<void>>> buckets(kProducers);
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p] {
      for (int i = 0; i < kPerProducer; ++i)
        buckets[p].push_back(pool.Submit([&counter] { ++counter; }));
    });
  }
  for (auto& t : producers) t.join();
  for (auto& b : buckets)
    for (auto& f : b) f.get();
  EXPECT_EQ(counter.load(), kProducers * kPerProducer);
}

TEST(ThreadPoolTest, ConcurrentSubmitFutureTaskPairingIntact) {
  deploy::ThreadPool pool(4);
  constexpr int kProducers = 8;
  constexpr int kPerProducer = 100;
  std::atomic<int> next_id{0};
  std::mutex mu;
  std::vector<std::future<int>> futs;
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&] {
      std::vector<std::future<int>> local;
      for (int i = 0; i < kPerProducer; ++i) {
        const int id = next_id.fetch_add(1);
        local.push_back(pool.Submit([id] { return id; }));
      }
      std::lock_guard<std::mutex> lk(mu);
      futs.insert(futs.end(), std::make_move_iterator(local.begin()),
                  std::make_move_iterator(local.end()));
    });
  }
  for (auto& t : producers) t.join();
  ASSERT_EQ(futs.size(), static_cast<size_t>(kProducers * kPerProducer));
  std::vector<int> got;
  got.reserve(futs.size());
  for (auto& f : futs) got.push_back(f.get());
  std::sort(got.begin(), got.end());
  for (int i = 0; i < static_cast<int>(got.size()); ++i) EXPECT_EQ(got[i], i);
}

TEST(ThreadPoolTest, DestructorJoinsWorkersAndDrainsNothing) {
  std::atomic<bool> ran{false};
  {
    deploy::ThreadPool pool(1);
    pool.Submit([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      ran = true;
    });
  }
  EXPECT_TRUE(ran.load());
}

}
