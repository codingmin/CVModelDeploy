add_library(cvmodeldeploy_model SHARED
  IModel.cpp
  ModelHelper.cpp
  ResNet50.cpp
  YoloV8.cpp
)

target_include_directories(cvmodeldeploy_model
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(cvmodeldeploy_model
  PUBLIC cvmodeldeploy_deploy cvmodeldeploy_postprocess ${OpenCV_LIBS}
  PRIVATE cvmodeldeploy_preprocess
)
set_target_properties(cvmodeldeploy_model PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
