add_library(app_common STATIC
  AppCommon.cpp
)

target_include_directories(app_common
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(app_common
  PUBLIC llmdeploy_deploy llmdeploy_preprocess llmdeploy_postprocess
)

add_executable(ResNet50Classify ClassifyMain.cpp)
target_link_libraries(ResNet50Classify
  PRIVATE app_common
)

add_executable(YoloV8Detect DetectMain.cpp)
target_link_libraries(YoloV8Detect
  PRIVATE app_common
)

set_target_properties(ResNet50Classify YoloV8Detect PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
