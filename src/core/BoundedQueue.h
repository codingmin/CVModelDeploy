#ifndef LLMDEPLOY_BOUNDED_QUEUE_H_
#define LLMDEPLOY_BOUNDED_QUEUE_H_

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <optional>
#include <queue>
#include <vector>

namespace deploy {

template <class T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap);
  bool Push(T v);
  std::optional<T> Pop();
  void Close();
  bool IsClosed() const;

 private:
  std::queue<T> m_queue;
  size_t m_cap;
  mutable std::mutex m_mu;
  std::condition_variable m_not_full;
  std::condition_variable m_not_empty;
  bool m_is_closed = false;
};

extern template class BoundedQueue<std::vector<float>>;

}

#endif
