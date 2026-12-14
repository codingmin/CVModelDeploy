#ifndef CVMODELDEPLOY_THREAD_POOL_H_
#define CVMODELDEPLOY_THREAD_POOL_H_

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace deploy {

inline constexpr int kMaxNumberOfThreads = 32;

class ThreadPool {
 public:
  explicit ThreadPool(size_t n) {
    if (n == 0 || n > kMaxNumberOfThreads) {
      throw std::invalid_argument(
          "ThreadPool must have at least one thread and not exceed maximum");
    }
    for (size_t i = 0; i < n; ++i) {
      m_workers.emplace_back([this] { WorkerLoop(); });
    }
  }

  ~ThreadPool() { StopAndJoin(); }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;

  template <class F>
  void Submit(F&& f) {
    auto task = std::make_shared<std::decay_t<F>>(std::forward<F>(f));
    std::unique_lock<std::mutex> lk(m_mu);
    if (m_stop) {
      throw std::logic_error("ThreadPool::Submit: pool is stopped");
    }
    m_tasks.emplace([this, task, seq = m_next_seq++] {
      try {
        (*task)();
      } catch (...) {
        RecordError(seq);
      }
    });
    lk.unlock();
    m_cv.notify_one();
  }

  void WaitStop() {
    StopAndJoin();
    std::exception_ptr error;
    {
      std::lock_guard<std::mutex> lk(m_mu);
      error = std::exchange(m_error, std::exception_ptr{});
    }
    if (error) {
      std::rethrow_exception(error);
    }
  }

 private:
  void StopAndJoin() {
    {
      std::lock_guard<std::mutex> lk(m_mu);
      m_stop = true;
    }
    m_cv.notify_all();
    for (auto& t : m_workers) {
      if (t.joinable()) {
        t.join();
      }
    }
  }

  void RecordError(uint64_t seq) {
    std::lock_guard<std::mutex> lk(m_mu);
    if (!m_error || seq < m_error_seq) {
      m_error = std::current_exception();
      m_error_seq = seq;
    }
  }

  void WorkerLoop() {
    try {
      for (;;) {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lk(m_mu);
          m_cv.wait(lk, [this] { return m_stop || !m_tasks.empty(); });
          if (m_stop && m_tasks.empty()) {
            return;
          }
          task = std::move(m_tasks.front());
          m_tasks.pop();
        }
        task();
      }
    } catch (const std::exception& e) {
      std::cerr << "error: worker loop exception, worker exits: " << e.what() << std::endl;
    } catch (...) {
      std::cerr << "error: worker loop unknown exception, worker exits" << std::endl;
    }
  }

  std::vector<std::thread> m_workers;
  std::queue<std::function<void()>> m_tasks;
  std::mutex m_mu;
  std::condition_variable m_cv;
  std::exception_ptr m_error;
  uint64_t m_error_seq = 0;
  uint64_t m_next_seq = 0;
  bool m_stop = false;
};

}

#endif
