cmake_minimum_required(VERSION 3.5)

project(FFS)

add_definitions(-w)

set(CMAKE_CUDA_ARCHITECTURES 60 61 62 70 72 75 86)
set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
enable_language(CXX CUDA)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -O3 -g")
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -Wall -g -ggdb")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall")

find_package(CUDA REQUIRED)

set(OpenCV_DIR /usr/local/lib/cmake/opencv4)
find_package(OpenCV REQUIRED)

set(TENSORRT_DIR /home/pswaction/TensorRT-10.10.0.31)
link_directories(${TENSORRT_DIR}/lib)

include_directories(
  ${CUDA_INCLUDE_DIRS}
  ${CUDA_TOOLKIT_INCLUDE}
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../../include
)

if(CUDA_TOOLKIT_INCLUDE)
  add_compile_options(-I${CUDA_TOOLKIT_INCLUDE})
endif()

add_executable(ffs_roi_test
  src/ffs_roi_test.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/ffs_engine.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../src/yolo.cpp
)

target_link_libraries(ffs_roi_test
  nvinfer
  nvinfer_plugin
  cudart
  ${OpenCV_LIBS}
)
