add_library(llmdeploy_core SHARED
  BoundedQueue.cpp
  InferPipeline.cpp
  PipeConsumer.cpp
  PipeProducer.cpp
  ThreadPool.cpp
)

target_include_directories(llmdeploy_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(llmdeploy_core PUBLIC Threads::Threads)
set_target_properties(llmdeploy_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
