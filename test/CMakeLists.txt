find_package(GTest REQUIRED)

set(LLMDEPLOY_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/fishOne.jpg")
set(LLMDEPLOY_YOLO_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/bus.jpg")

add_executable(LLMDeployTests
  main.cpp
  app/test_AppCommon.cpp
  common/test_CocoLabels.cpp
  common/test_ImagenetLabels.cpp
  common/test_Logger.cpp
  core/test_BoundedQueue.cpp
  core/test_InferPipeline.cpp
  core/test_PipeConsumer.cpp
  core/test_PipeProducer.cpp
  core/test_ThreadPool.cpp
  deploy/test_ModelDeploy.cpp
  deploy/test_ModelDeployImpTensorRT.cpp
  deploy/test_Tensor.cpp
  model/test_ModelHelper.cpp
  model/test_ResNet50.cpp
  model/test_YoloV8.cpp
  postprocess/test_Visualize.cpp
  postprocess/test_YoloDetect.cpp
  preprocess/test_ImagePreprocess.cpp
  preprocess/test_Letterbox.cpp
)
target_include_directories(LLMDeployTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(LLMDeployTests PRIVATE
  TEST_ASSET="${LLMDEPLOY_TEST_ASSET}"
  YOLO_TEST_ASSET="${LLMDEPLOY_YOLO_TEST_ASSET}")
target_link_libraries(LLMDeployTests PRIVATE
  GTest::gtest app_common llmdeploy_model llmdeploy_deploy llmdeploy_preprocess llmdeploy_postprocess
  ${OpenCV_LIBS} CUDA::cudart_static)
add_test(NAME LLMDeployTests COMMAND LLMDeployTests)
