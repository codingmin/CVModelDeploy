find_package(GTest REQUIRED)

set(LLMDEPLOY_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/fishOne.jpg")
set(LLMDEPLOY_YOLO_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/bus.jpg")

add_executable(LLMDeployTests
  main.cpp
  test_AppCommon.cpp
  test_BoundedQueue.cpp
  test_CocoLabels.cpp
  test_ImagePreprocess.cpp
  test_ImagenetLabels.cpp
  test_InferPipeline.cpp
  test_Letterbox.cpp
  test_Logger.cpp
  test_ModelDeploy.cpp
  test_ModelDeployImpTensorRT.cpp
  test_PipeConsumer.cpp
  test_PipeProducer.cpp
  test_Tensor.cpp
  test_ThreadPool.cpp
  test_Visualize.cpp
  test_YoloDetect.cpp
)
target_include_directories(LLMDeployTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(LLMDeployTests PRIVATE
  TEST_ASSET="${LLMDEPLOY_TEST_ASSET}"
  YOLO_TEST_ASSET="${LLMDEPLOY_YOLO_TEST_ASSET}")
target_link_libraries(LLMDeployTests PRIVATE
  GTest::gtest app_common llmdeploy_deploy llmdeploy_preprocess llmdeploy_postprocess
  ${OpenCV_LIBS} CUDA::cudart_static)
add_test(NAME LLMDeployTests COMMAND LLMDeployTests)
