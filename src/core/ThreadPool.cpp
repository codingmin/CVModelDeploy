#include "core/ThreadPool.h"

#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace deploy {

ThreadPool::ThreadPool(size_t n) {
  if (n == 0 || n > kMaxNumberOfThreads) {
    throw std::invalid_argument("ThreadPool must have at least one thread and not exceed maximum");
  }
  for (size_t i = 0; i < n; ++i) {
    m_workers.emplace_back([this] { WorkerLoop(); });
  }
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lk(m_mu);
    m_stop = true;
  }
  m_cv.notify_all();
  for (auto& t : m_workers) {
    t.join();
  }
}

void ThreadPool::Enqueue(std::function<void()> task) {
  {
    std::lock_guard<std::mutex> lk(m_mu);
    m_tasks.push(std::move(task));
  }
  m_cv.notify_one();
}

void ThreadPool::WorkerLoop() {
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

}
