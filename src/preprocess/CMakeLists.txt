add_library(cvmodeldeploy_preprocess SHARED
  GpuLetterbox.cpp
  GpuLetterbox.cu
  ImagePreprocess.cpp
  Letterbox.cpp
)

target_include_directories(cvmodeldeploy_preprocess
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(cvmodeldeploy_preprocess
  PUBLIC ${OpenCV_LIBS} CUDA::cudart
)
set_property(TARGET cvmodeldeploy_preprocess PROPERTY CUDA_RUNTIME_LIBRARY Shared)
target_compile_options(cvmodeldeploy_preprocess PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
set_target_properties(cvmodeldeploy_preprocess PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
