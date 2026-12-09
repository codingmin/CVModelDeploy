#ifndef LLMDEPLOY_PIPE_PRODUCER_H_
#define LLMDEPLOY_PIPE_PRODUCER_H_

#include <cstddef>
#include <future>
#include <optional>
#include <utility>
#include <vector>

#include "core/BoundedQueue.h"
#include "core/ThreadPool.h"

namespace deploy {

template <class T, class Queue = BoundedQueue<T>>
class PipeProducer {
 public:
  PipeProducer(Queue& out, size_t workers);
  ~PipeProducer();

  PipeProducer(const PipeProducer&) = delete;
  PipeProducer& operator=(const PipeProducer&) = delete;
  PipeProducer(PipeProducer&&) = delete;
  PipeProducer& operator=(PipeProducer&&) = delete;

  template <class F>
  void Submit(F&& make_item) {
    m_futures.push_back(m_pool.Submit([this, make_item = std::forward<F>(make_item)]() mutable {
      if (IsOutputClosed()) {
        return;
      }
      PushItem(make_item());
    }));
  }

  void WaitAll();

 private:
  bool IsOutputClosed() const;
  void PushItem(std::optional<T> item);

  Queue& m_out;
  ThreadPool m_pool;
  std::vector<std::future<void>> m_futures;
};

extern template class PipeProducer<std::vector<float>>;

}

#endif
