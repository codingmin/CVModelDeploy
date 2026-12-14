add_library(cvmodeldeploy_preprocess SHARED
  ImagePreprocess.cpp
  Letterbox.cpp
)

target_include_directories(cvmodeldeploy_preprocess
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(cvmodeldeploy_preprocess
  PUBLIC ${OpenCV_LIBS}
)
set_target_properties(cvmodeldeploy_preprocess PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
