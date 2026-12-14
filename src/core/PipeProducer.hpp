#ifndef CVMODELDEPLOY_PIPE_PRODUCER_H_
#define CVMODELDEPLOY_PIPE_PRODUCER_H_

#include <cstddef>
#include <optional>
#include <utility>

#include "core/BoundedQueue.hpp"
#include "core/ThreadPool.hpp"

namespace deploy {

template <class T, class Queue = BoundedQueue<T>>
class PipeProducer {
 public:
  PipeProducer(Queue& out, size_t workers) : m_out(out), m_pool(workers) {}

  ~PipeProducer() { m_out.Close(); }

  PipeProducer(const PipeProducer&) = delete;
  PipeProducer& operator=(const PipeProducer&) = delete;
  PipeProducer(PipeProducer&&) = delete;
  PipeProducer& operator=(PipeProducer&&) = delete;

  template <class F>
  void Submit(F&& make_item) {
    m_pool.Submit([this, make_item = std::forward<F>(make_item)]() mutable {
      if (IsOutputClosed()) {
        return;
      }
      PushItem(make_item());
    });
  }

  void WaitStop() {
    try {
      m_pool.WaitStop();
    } catch (...) {
      m_out.Close();
      throw;
    }
    m_out.Close();
  }

 private:
  bool IsOutputClosed() const { return m_out.IsClosed(); }

  void PushItem(std::optional<T> item) {
    if (item) {
      m_out.Push(std::move(*item));
    }
  }

  Queue& m_out;
  ThreadPool m_pool;
};

}

#endif
