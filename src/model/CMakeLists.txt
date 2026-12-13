add_library(llmdeploy_model SHARED
  IModel.cpp
  ModelHelper.cpp
  ResNet50.cpp
  YoloV8.cpp
)

target_include_directories(llmdeploy_model
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(llmdeploy_model
  PUBLIC llmdeploy_deploy llmdeploy_postprocess ${OpenCV_LIBS}
  PRIVATE llmdeploy_preprocess
)
set_target_properties(llmdeploy_model PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
