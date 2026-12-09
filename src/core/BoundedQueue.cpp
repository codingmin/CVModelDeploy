#include "core/BoundedQueue.h"

#include <mutex>
#include <stdexcept>
#include <utility>

namespace deploy {

template <class T>
BoundedQueue<T>::BoundedQueue(size_t cap) : m_cap(cap) {
  if (cap == 0) {
    throw std::invalid_argument("BoundedQueue capacity must be at least one");
  }
}

template <class T>
bool BoundedQueue<T>::Push(T v) {
  std::unique_lock<std::mutex> lk(m_mu);
  m_not_full.wait(lk, [this] { return m_queue.size() < m_cap || m_is_closed; });
  if (m_is_closed) {
    return false;
  }
  m_queue.push(std::move(v));
  m_not_empty.notify_one();
  return true;
}

template <class T>
std::optional<T> BoundedQueue<T>::Pop() {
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

template <class T>
void BoundedQueue<T>::Close() {
  std::lock_guard<std::mutex> lk(m_mu);
  m_is_closed = true;
  m_not_empty.notify_all();
  m_not_full.notify_all();
}

template <class T>
bool BoundedQueue<T>::IsClosed() const {
  std::lock_guard<std::mutex> lk(m_mu);
  return m_is_closed;
}

#ifndef LLMDEPLOY_CORE_NO_EXPORTED_INSTANTIATION
template class BoundedQueue<std::vector<float>>;
#endif

}
