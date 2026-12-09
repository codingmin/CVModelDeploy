find_package(GTest REQUIRED)

set(LLMDEPLOY_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/fishOne.jpg")

add_executable(LLMDeployTests
  main.cpp
  test_bounded_queue.cpp
  test_common_define.cpp
  test_InferPipeline.cpp
  test_logger.cpp
  test_ModelDeploy.cpp
  test_ModelDeployImpHelper.cpp
  test_ModelDeployTensorRT.cpp
  test_PipeConsumer.cpp
  test_PipeProducer.cpp
  test_thread_pool.cpp
)
target_include_directories(LLMDeployTests PRIVATE ${CMAKE_SOURCE_DIR}/src ${CUDA_INCLUDE_DIRS})
target_compile_definitions(LLMDeployTests PRIVATE TEST_ASSET="${LLMDEPLOY_TEST_ASSET}")
target_link_libraries(LLMDeployTests PRIVATE
  GTest::gtest llmdeploy_deploy ${OpenCV_LIBS} nvinfer pthread ${CUDA_LIBRARIES})
add_test(NAME LLMDeployTests COMMAND LLMDeployTests)
