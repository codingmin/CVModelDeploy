add_library(llmdeploy_preprocess SHARED
  ImagePreprocess.cpp
  Letterbox.cpp
)

target_include_directories(llmdeploy_preprocess
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(llmdeploy_preprocess
  PUBLIC ${OpenCV_LIBS}
)
set_target_properties(llmdeploy_preprocess PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
