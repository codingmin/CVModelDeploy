CMAKE_MINIMUM_REQUIRED(VERSION 3.10)

project(ModelDeployTensorRT CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

#add_compile_options(-g)

find_package(OpenCV REQUIRED)
find_package(CUDA REQUIRED)
find_package(Threads REQUIRED)

add_subdirectory(src/core)
add_subdirectory(src/deploy)

add_executable(ModelDeployTensorRT src/main.cpp)
target_include_directories(ModelDeployTensorRT PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(ModelDeployTensorRT PRIVATE llmdeploy_deploy ${OpenCV_LIBS})

file(COPY ${CMAKE_SOURCE_DIR}/assets/fishOne.jpg DESTINATION ${CMAKE_BINARY_DIR})

option(LLMDEPLOY_BUILD_TESTS "Build unit tests" ON)
if(LLMDEPLOY_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()
