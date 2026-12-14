#ifndef CVMODELDEPLOY_BOUNDED_QUEUE_H_
#define CVMODELDEPLOY_BOUNDED_QUEUE_H_

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace deploy {

template <class T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap) : m_cap(cap) {
    if (cap == 0) {
      throw std::invalid_argument("BoundedQueue capacity must be at least one");
    }
  }

  bool Push(T v) {
    std::unique_lock<std::mutex> lk(m_mu);
    m_not_full.wait(lk, [this] { return m_queue.size() < m_cap || m_is_closed; });
    if (m_is_closed) {
      return false;
    }
    m_queue.push(std::move(v));
    m_not_empty.notify_one();
    return true;
  }

  std::optional<T> Pop() {
    std::unique_lock<std::mutex> lk(m_mu);
    m_not_empty.wait(lk, [this] { return !m_queue.empty() || m_is_closed; });
    if (m_queue.empty()) {
      return std::nullopt;
    }
    std::optional<T> v(std::move(m_queue.front()));
    m_queue.pop();
    m_not_full.notify_one();
    return v;
  }

  void Close() {
    std::lock_guard<std::mutex> lk(m_mu);
    m_is_closed = true;
    m_not_empty.notify_all();
    m_not_full.notify_all();
  }

  bool IsClosed() const {
    std::lock_guard<std::mutex> lk(m_mu);
    return m_is_closed;
  }

 private:
  std::queue<T> m_queue;
  size_t m_cap;
  mutable std::mutex m_mu;
  std::condition_variable m_not_full;
  std::condition_variable m_not_empty;
  bool m_is_closed = false;
};

}

#endif
