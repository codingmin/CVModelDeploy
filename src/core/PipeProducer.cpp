#include "core/PipeProducer.h"

#include <exception>
#include <utility>

namespace deploy {

template <class T, class Queue>
PipeProducer<T, Queue>::PipeProducer(Queue& out, size_t workers) : m_out(out), m_pool(workers) {}

template <class T, class Queue>
PipeProducer<T, Queue>::~PipeProducer() {
  m_out.Close();
}

template <class T, class Queue>
bool PipeProducer<T, Queue>::IsOutputClosed() const {
  return m_out.IsClosed();
}

template <class T, class Queue>
void PipeProducer<T, Queue>::PushItem(std::optional<T> item) {
  if (item) {
    m_out.Push(std::move(*item));
  }
}

template <class T, class Queue>
void PipeProducer<T, Queue>::WaitAll() {
  std::exception_ptr first_error;
  for (auto& fut : m_futures) {
    try {
      fut.get();
    } catch (...) {
      if (!first_error) {
        first_error = std::current_exception();
      }
    }
  }
  m_out.Close();
  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

#ifndef LLMDEPLOY_CORE_NO_EXPORTED_INSTANTIATION
template class PipeProducer<std::vector<float>>;
#endif

}
