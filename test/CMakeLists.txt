find_package(GTest REQUIRED)

set(CVMODELDEPLOY_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/fishOne.jpg")
set(CVMODELDEPLOY_YOLO_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/bus.jpg")

add_executable(CVModelDeployTests
  main.cpp
  app/test_AppCommon.cpp
  common/test_CocoLabels.cpp
  common/test_ImagenetLabels.cpp
  common/test_Logger.cpp
  common/test_Sha256.cpp
  core/test_BoundedQueue.cpp
  core/test_InferPipeline.cpp
  core/test_PipeConsumer.cpp
  core/test_PipeProducer.cpp
  core/test_ThreadPool.cpp
  deploy/test_ModelDeploy.cpp
  deploy/test_EngineCache.cpp
  deploy/test_ModelDeployImpTensorRT.cpp
  deploy/test_Tensor.cpp
  model/test_ModelHelper.cpp
  model/test_ResNet50.cpp
  model/test_YoloV8.cpp
  postprocess/test_Visualize.cpp
  postprocess/test_YoloDetect.cpp
  preprocess/test_GpuLetterbox.cpp
  preprocess/test_ImagePreprocess.cpp
  preprocess/test_Letterbox.cpp
)
target_include_directories(CVModelDeployTests PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(CVModelDeployTests PRIVATE
  TEST_ASSET="${CVMODELDEPLOY_TEST_ASSET}"
  YOLO_TEST_ASSET="${CVMODELDEPLOY_YOLO_TEST_ASSET}")
target_link_libraries(CVModelDeployTests PRIVATE
  GTest::gtest app_common cvmodeldeploy_model cvmodeldeploy_deploy cvmodeldeploy_preprocess cvmodeldeploy_postprocess
  ${OpenCV_LIBS} CUDA::cudart_static)
add_test(NAME CVModelDeployTests COMMAND CVModelDeployTests)
