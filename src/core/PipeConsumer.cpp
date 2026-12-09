#include "core/PipeConsumer.h"

#include <iostream>
#include <utility>

namespace deploy {

template <class T, class Queue>
PipeConsumer<T, Queue>::PipeConsumer(Queue& in, Handler handler)
    : m_in(in), m_handler(std::move(handler)), m_thread([this] { RunLoop(); }) {}

template <class T, class Queue>
PipeConsumer<T, Queue>::~PipeConsumer() {
  Shutdown();
  if (m_error) {
    ReportDiscardedError();
  }
}

template <class T, class Queue>
void PipeConsumer<T, Queue>::Join() {
  Shutdown();
  if (m_error) {
    std::rethrow_exception(std::exchange(m_error, std::exception_ptr{}));
  }
}

template <class T, class Queue>
void PipeConsumer<T, Queue>::Shutdown() {
  m_in.Close();
  if (m_thread.joinable()) {
    m_thread.join();
  }
}

template <class T, class Queue>
void PipeConsumer<T, Queue>::RunLoop() {
  try {
    while (auto item = m_in.Pop()) {
      m_handler(std::move(*item));
    }
  } catch (...) {
    m_error = std::current_exception();
  }
  m_in.Close();
}

template <class T, class Queue>
void PipeConsumer<T, Queue>::ReportDiscardedError() {
  try {
    std::rethrow_exception(m_error);
  } catch (const std::exception& e) {
    std::cerr << "error: consumer thread error discarded: " << e.what() << std::endl;
  } catch (...) {
    std::cerr << "error: consumer thread unknown error discarded" << std::endl;
  }
}

#ifndef LLMDEPLOY_CORE_NO_EXPORTED_INSTANTIATION
template class PipeConsumer<std::vector<float>>;
#endif

}
