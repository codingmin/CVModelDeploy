add_library(llmdeploy_deploy SHARED
  ModelDeploy.cpp
  ModelDeployImpTensorRT.cpp
)

target_include_directories(llmdeploy_deploy
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(llmdeploy_deploy
  PUBLIC Threads::Threads
  PRIVATE CUDA::cudart_static nvinfer nvonnxparser
)
set_target_properties(llmdeploy_deploy PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
