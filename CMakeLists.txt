CMAKE_MINIMUM_REQUIRED(VERSION 3.28)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures, e.g. 89 or 75;86;89")
endif()

project(CVModelDeploy CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra)

find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_subdirectory(src/deploy)
add_subdirectory(src/preprocess)
add_subdirectory(src/postprocess)
add_subdirectory(src/model)
add_subdirectory(src/app)

file(COPY ${CMAKE_SOURCE_DIR}/assets/fishOne.jpg ${CMAKE_SOURCE_DIR}/assets/bus.jpg
  DESTINATION ${CMAKE_BINARY_DIR})

option(CVMODELDEPLOY_BUILD_TESTS "Build unit tests" ON)
if(CVMODELDEPLOY_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()
