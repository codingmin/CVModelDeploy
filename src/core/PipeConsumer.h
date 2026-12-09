#ifndef LLMDEPLOY_PIPE_CONSUMER_H_
#define LLMDEPLOY_PIPE_CONSUMER_H_

#include <exception>
#include <functional>
#include <thread>
#include <vector>

#include "core/BoundedQueue.h"

namespace deploy {

template <class T, class Queue = BoundedQueue<T>>
class PipeConsumer {
 public:
  using Handler = std::function<void(T)>;

  PipeConsumer(Queue& in, Handler handler);
  ~PipeConsumer();

  PipeConsumer(const PipeConsumer&) = delete;
  PipeConsumer& operator=(const PipeConsumer&) = delete;
  PipeConsumer(PipeConsumer&&) = delete;
  PipeConsumer& operator=(PipeConsumer&&) = delete;

  void Join();

 private:
  void Shutdown();
  void RunLoop();
  void ReportDiscardedError();

  Queue& m_in;
  Handler m_handler;
  std::exception_ptr m_error;
  std::thread m_thread;
};

extern template class PipeConsumer<std::vector<float>>;

}

#endif
