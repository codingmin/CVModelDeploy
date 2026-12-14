add_library(cvmodeldeploy_postprocess SHARED
  Visualize.cpp
  YoloDetect.cpp
)

target_include_directories(cvmodeldeploy_postprocess
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(cvmodeldeploy_postprocess
  PUBLIC ${OpenCV_LIBS}
)
set_target_properties(cvmodeldeploy_postprocess PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
