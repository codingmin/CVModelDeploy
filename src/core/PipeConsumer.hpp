#ifndef CVMODELDEPLOY_PIPE_CONSUMER_H_
#define CVMODELDEPLOY_PIPE_CONSUMER_H_

#include <exception>
#include <functional>
#include <iostream>
#include <utility>

#include "core/BoundedQueue.hpp"
#include "core/ThreadPool.hpp"

namespace deploy {

template <class T, class Queue = BoundedQueue<T>>
class PipeConsumer {
 public:
  using Handler = std::function<void(T)>;

  PipeConsumer(Queue& in, Handler handler) : m_in(in), m_handler(std::move(handler)), m_pool(1) {
    m_pool.Submit([this] { RunLoop(); });
  }

  ~PipeConsumer() {
    m_in.Close();
    try {
      m_pool.WaitStop();
    } catch (...) {
      ReportDiscardedError(std::current_exception());
    }
  }

  PipeConsumer(const PipeConsumer&) = delete;
  PipeConsumer& operator=(const PipeConsumer&) = delete;
  PipeConsumer(PipeConsumer&&) = delete;
  PipeConsumer& operator=(PipeConsumer&&) = delete;

  void WaitStop() {
    m_in.Close();
    m_pool.WaitStop();
  }

 private:
  void RunLoop() {
    try {
      while (auto item = m_in.Pop()) {
        m_handler(std::move(*item));
      }
    } catch (...) {
      m_in.Close();
      throw;
    }
    m_in.Close();
  }

  void ReportDiscardedError(std::exception_ptr error) {
    try {
      std::rethrow_exception(error);
    } catch (const std::exception& e) {
      std::cerr << "error: consumer thread error discarded: " << e.what() << std::endl;
    } catch (...) {
      std::cerr << "error: consumer thread unknown error discarded" << std::endl;
    }
  }

  Queue& m_in;
  Handler m_handler;
  ThreadPool m_pool;
};

}

#endif
