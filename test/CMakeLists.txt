find_package(GTest REQUIRED)

set(LLMDEPLOY_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/fishOne.jpg")

function(llmdeploy_add_test name)
  cmake_parse_arguments(ARG "" "" "SRCS;LIBS" ${ARGN})
  add_executable(${name} ${name}.cpp ${ARG_SRCS})
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(${name} PRIVATE TEST_ASSET="${LLMDEPLOY_TEST_ASSET}")
  target_link_libraries(${name} GTest::gtest_main pthread ${ARG_LIBS})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

llmdeploy_add_test(test_bounded_queue)
llmdeploy_add_test(test_thread_pool)
llmdeploy_add_test(test_infer_pipeline
  SRCS ${CMAKE_SOURCE_DIR}/src/deploy/ModelDeployHelper.cpp
  LIBS ${OpenCV_LIBS})
llmdeploy_add_test(test_ModelDeployHelper
  SRCS ${CMAKE_SOURCE_DIR}/src/deploy/ModelDeployHelper.cpp
  LIBS ${OpenCV_LIBS})
llmdeploy_add_test(test_ModelDeployTensorRT
  SRCS ${CMAKE_SOURCE_DIR}/src/deploy/ModelDeployHelper.cpp
       ${CMAKE_SOURCE_DIR}/src/deploy/ModelDeployTensorRT.cpp
  LIBS ${OpenCV_LIBS} ${CUDA_LIBRARIES} nvinfer nvonnxparser)
llmdeploy_add_test(test_logger
  LIBS nvinfer)
llmdeploy_add_test(test_common_define)
