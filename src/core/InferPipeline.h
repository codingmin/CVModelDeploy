#ifndef LLMDEPLOY_INFER_PIPELINE_H_
#define LLMDEPLOY_INFER_PIPELINE_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/BoundedQueue.h"
#include "core/PipeConsumer.h"
#include "core/PipeProducer.h"

namespace deploy {

template <class Input, class Item, class Queue = BoundedQueue<Item>>
class InferPipeline {
 public:
  using MakeItem = std::function<std::optional<Item>(const Input&)>;
  using Handler = std::function<void(Item)>;

  InferPipeline() = default;
  ~InferPipeline() = default;

  InferPipeline(const InferPipeline&) = delete;
  InferPipeline& operator=(const InferPipeline&) = delete;
  InferPipeline(InferPipeline&&) = delete;
  InferPipeline& operator=(InferPipeline&&) = delete;

  void SetPipe(std::shared_ptr<Queue> pipe);
  void SetPipe(size_t cap);
  void SetProducer(size_t workers, MakeItem make_item);
  void SetConsumer(Handler handler);
  void Start();
  void Submit(Input input);
  void WaitStop();

 private:
  enum class State { kNew, kRunning, kStopped };

  void CheckConfigurable() const;

  std::shared_ptr<Queue> m_pipe;
  size_t m_workers = 1;
  MakeItem m_make_item;
  Handler m_handler;
  std::optional<PipeProducer<Item, Queue>> m_producer;
  std::optional<PipeConsumer<Item, Queue>> m_consumer;
  State m_state = State::kNew;
};

extern template class InferPipeline<std::string, std::vector<float>>;

}

#endif
