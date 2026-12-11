#include "core/ThreadPool.hpp"

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

TEST(ThreadPoolTest, ConstructWithZeroThreadsThrows) {
  EXPECT_THROW(deploy::ThreadPool pool(0), std::invalid_argument);
  EXPECT_THROW(deploy::ThreadPool pool(33), std::invalid_argument);
}

TEST(ThreadPoolTest, WaitStopRunsAllQueuedTasks) {
  deploy::ThreadPool pool(4);
  std::atomic<int> counter{0};
  for (int i = 0; i < 1000; ++i) {
    pool.Submit([&counter] { ++counter; });
  }
  pool.WaitStop();
  EXPECT_EQ(counter.load(), 1000);
}

TEST(ThreadPoolTest, SubmitWorksWithMaxThreadCount) {
  deploy::ThreadPool pool(32);
  std::atomic<int> counter{0};
  pool.Submit([&counter] { ++counter; });
  pool.WaitStop();
  EXPECT_EQ(counter.load(), 1);
}

TEST(ThreadPoolTest, TasksRunConcurrently) {
  deploy::ThreadPool pool(4);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 4; ++i) {
    pool.Submit([] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); });
  }
  pool.WaitStop();
  const double ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(ms, 250.0);
}

TEST(ThreadPoolTest, ConcurrentSubmitFromManyThreadsNoLoss) {
  deploy::ThreadPool pool(4);
  constexpr int kProducers = 8;
  constexpr int kPerProducer = 250;
  std::atomic<int> counter{0};
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&counter, &pool] {
      for (int i = 0; i < kPerProducer; ++i) {
        pool.Submit([&counter] { ++counter; });
      }
    });
  }
  for (auto& t : producers) {
    t.join();
  }
  pool.WaitStop();
  EXPECT_EQ(counter.load(), kProducers * kPerProducer);
}

TEST(ThreadPoolTest, TaskExceptionRethrownByWaitStop) {
  deploy::ThreadPool pool(2);
  pool.Submit([]() -> int { throw std::runtime_error("boom"); });
  EXPECT_THROW(pool.WaitStop(), std::runtime_error);
}

TEST(ThreadPoolTest, WaitStopKeepsExceptionType) {
  deploy::ThreadPool pool(2);
  pool.Submit([] { throw std::invalid_argument("bad"); });
  EXPECT_THROW(pool.WaitStop(), std::invalid_argument);
}

TEST(ThreadPoolTest, FailingTaskDoesNotStopWorker) {
  deploy::ThreadPool pool(1);
  std::atomic<int> counter{0};
  pool.Submit([] { throw std::runtime_error("boom"); });
  for (int i = 0; i < 100; ++i) {
    pool.Submit([&counter] { ++counter; });
  }
  EXPECT_THROW(pool.WaitStop(), std::runtime_error);
  EXPECT_EQ(counter.load(), 100);
}

TEST(ThreadPoolTest, WaitStopRethrowsFirstSubmittedFailure) {
  deploy::ThreadPool pool(1);
  pool.Submit([] {});
  pool.Submit([] { throw std::runtime_error("first"); });
  pool.Submit([] { throw std::runtime_error("second"); });
  try {
    pool.WaitStop();
    FAIL() << "WaitStop should rethrow";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "first");
  }
}

TEST(ThreadPoolTest, FirstSubmittedFailureWinsWhenAnotherTaskFailsEarlier) {
  deploy::ThreadPool pool(2);
  std::atomic<bool> later_failed{false};
  pool.Submit([&later_failed] {
    while (!later_failed.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("first");
  });
  pool.Submit([&later_failed] {
    later_failed = true;
    throw std::runtime_error("second");
  });
  try {
    pool.WaitStop();
    FAIL() << "WaitStop should rethrow";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ(e.what(), "first");
  }
}

TEST(ThreadPoolTest, WaitStopRethrowsOnlyOnce) {
  deploy::ThreadPool pool(1);
  pool.Submit([] { throw std::runtime_error("boom"); });
  EXPECT_THROW(pool.WaitStop(), std::runtime_error);
  EXPECT_NO_THROW(pool.WaitStop());
}

TEST(ThreadPoolTest, SubmitAfterWaitStopThrows) {
  deploy::ThreadPool pool(1);
  pool.WaitStop();
  EXPECT_THROW(pool.Submit([] {}), std::logic_error);
}

TEST(ThreadPoolTest, DestructorFinishesQueuedTasks) {
  std::atomic<bool> ran{false};
  {
    deploy::ThreadPool pool(1);
    pool.Submit([&ran] {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      ran = true;
    });
  }
  EXPECT_TRUE(ran.load());
}

TEST(ThreadPoolTest, DestructorDiscardsTaskError) {
  auto run = [] {
    deploy::ThreadPool pool(1);
    pool.Submit([] { throw std::runtime_error("boom"); });
  };
  EXPECT_NO_THROW(run());
}

}
