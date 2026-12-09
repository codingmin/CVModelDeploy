#include "core/InferPipeline.h"

#include <stdexcept>
#include <utility>

namespace deploy {

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::SetPipe(std::shared_ptr<Queue> pipe) {
  CheckConfigurable();
  m_pipe = std::move(pipe);
}

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::SetPipe(size_t cap) {
  CheckConfigurable();
  m_pipe = std::make_shared<Queue>(cap);
}

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::SetProducer(size_t workers, MakeItem make_item) {
  CheckConfigurable();
  m_workers = workers;
  m_make_item = std::move(make_item);
}

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::SetConsumer(Handler handler) {
  CheckConfigurable();
  m_handler = std::move(handler);
}

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::Start() {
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

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::Submit(Input input) {
  if (m_state != State::kRunning) {
    throw std::logic_error("InferPipeline::Submit: pipeline is not running");
  }
  m_producer->Submit(
      [this, input = std::move(input)]() -> std::optional<Item> { return m_make_item(input); });
}

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::WaitStop() {
  if (m_state != State::kRunning) {
    return;
  }
  m_state = State::kStopped;
  try {
    m_producer->WaitAll();
  } catch (...) {
    m_consumer.reset();
    throw;
  }
  m_consumer->Join();
}

template <class Input, class Item, class Queue>
void InferPipeline<Input, Item, Queue>::CheckConfigurable() const {
  if (m_state != State::kNew) {
    throw std::logic_error("InferPipeline: SetPipe, SetProducer and SetConsumer need kNew state");
  }
}

#ifndef LLMDEPLOY_CORE_NO_EXPORTED_INSTANTIATION
template class InferPipeline<std::string, std::vector<float>>;
#endif

}
