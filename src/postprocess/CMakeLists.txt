add_library(llmdeploy_postprocess SHARED
  Visualize.cpp
  YoloDetect.cpp
)

target_include_directories(llmdeploy_postprocess
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(llmdeploy_postprocess
  PUBLIC ${OpenCV_LIBS}
)
set_target_properties(llmdeploy_postprocess PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
