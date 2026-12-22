add_library(cvmodeldeploy_deploy SHARED
  EngineCache.cpp
  ModelDeploy.cpp
  ModelDeployImpTensorRT.cpp
)

target_include_directories(cvmodeldeploy_deploy
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(cvmodeldeploy_deploy
  PUBLIC Threads::Threads
  PRIVATE CUDA::cudart_static nvinfer nvonnxparser
)
set_target_properties(cvmodeldeploy_deploy PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
