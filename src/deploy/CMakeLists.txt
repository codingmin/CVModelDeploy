add_library(llmdeploy_deploy SHARED
  ModelDeploy.cpp
  ModelDeployImpBase.cpp
  ModelDeployImpHelper.cpp
  ModelDeployImpTensorRT.cpp
)

target_include_directories(llmdeploy_deploy
  PUBLIC ${PROJECT_SOURCE_DIR}/src
  PRIVATE ${CUDA_INCLUDE_DIRS}
)
target_link_libraries(llmdeploy_deploy
  PUBLIC llmdeploy_core
  PRIVATE ${OpenCV_LIBS} ${CUDA_LIBRARIES} nvinfer nvonnxparser
)
set_target_properties(llmdeploy_deploy PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
