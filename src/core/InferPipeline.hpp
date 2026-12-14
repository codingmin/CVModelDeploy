#ifndef CVMODELDEPLOY_INFER_PIPELINE_H_
#define CVMODELDEPLOY_INFER_PIPELINE_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "core/BoundedQueue.hpp"
#include "core/PipeConsumer.hpp"
#include "core/PipeProducer.hpp"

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

  void SetPipe(std::shared_ptr<Queue> pipe) {
    CheckConfigurable();
    m_pipe = std::move(pipe);
  }

  void SetPipe(size_t cap) {
    CheckConfigurable();
    m_pipe = std::make_shared<Queue>(cap);
  }

  void SetProducer(size_t workers, MakeItem make_item) {
    CheckConfigurable();
    m_workers = workers;
    m_make_item = std::move(make_item);
  }

  void SetConsumer(Handler handler) {
    CheckConfigurable();
    m_handler = std::move(handler);
  }

  void Start() {
    if (m_state != State::kNew) {
      throw std::logic_error("InferPipeline::Start: Start can be called only once");
    }
    if (!m_pipe || !m_make_item || !m_handler) {
      throw std::invalid_argument("InferPipeline::Start: pipe, producer and consumer must be set");
    }
    m_state = State::kStopped;
    m_producer.emplace(*m_pipe, m_workers);
    m_consumer.emplace(*m_pipe, std::move(m_handler));
    m_state = State::kRunning;
  }

  void Submit(Input input) {
    if (m_state != State::kRunning) {
      throw std::logic_error("InferPipeline::Submit: pipeline is not running");
    }
    m_producer->Submit(
        [this, input = std::move(input)]() -> std::optional<Item> { return m_make_item(input); });
  }

  void WaitStop() {
    if (m_state != State::kRunning) {
      return;
    }
    m_state = State::kStopped;
    try {
      m_producer->WaitStop();
    } catch (...) {
      m_consumer.reset();
      throw;
    }
    m_consumer->WaitStop();
  }

 private:
  enum class State { kNew, kRunning, kStopped };

  void CheckConfigurable() const {
    if (m_state != State::kNew) {
      throw std::logic_error("InferPipeline: SetPipe, SetProducer and SetConsumer need kNew state");
    }
  }

  std::shared_ptr<Queue> m_pipe;
  size_t m_workers = 1;
  MakeItem m_make_item;
  Handler m_handler;
  std::optional<PipeProducer<Item, Queue>> m_producer;
  std::optional<PipeConsumer<Item, Queue>> m_consumer;
  State m_state = State::kNew;
};

}

#endif
