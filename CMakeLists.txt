cmake_minimum_required(VERSION 3.5)

project(binocular_camera)

# 若不想编译时有警告，可注释或保留
add_definitions(-w)

# CUDA 配置
set(CMAKE_CUDA_ARCHITECTURES 60 61 62 70 72 75 86)
set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
enable_language(CXX CUDA)

# 通用编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -O3 -g")
set(CMAKE_BUILD_TYPE Release)
#option(CUDA_USE_STATIC_CUDA_RUNTIME OFF)

# Debug/Release 的额外选项（可按需保留）
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -Wall -g -ggdb")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Wall")

# ROS 2 相关
#find_package(ament_cmake REQUIRED)
#find_package(rclcpp REQUIRED)
#find_package(std_msgs REQUIRED)
#find_package(sensor_msgs REQUIRED)
#find_package(base_interfaces REQUIRED)
#find_package(tf2_ros REQUIRED)
#find_package(geometry_msgs REQUIRED)
#find_package(tf2_geometry_msgs REQUIRED)

# 若使用ROS IDL等
#find_package(rosidl_default_generators REQUIRED)

# 第三方库
## 1) EIGEN
set(Eigen3_DIRS /usr/share/eigen3/cmake)
find_package(Eigen3 REQUIRED)

## 2) CUDA
find_package(CUDA REQUIRED)
#set(CUDA_INCLUDE_DIRS /usr/local/cuda-11.8/targets/x86_64-linux/lib/;/usr/lib/;/usr/local/cuda/include)

## 3) OpenCV
set(OpenCV_DIR /usr/local/lib/cmake/opencv4)
find_package(OpenCV REQUIRED)

# 4) PCL
set(PCL_DIR /usr/local/share/pcl-1.13)
find_package(PCL REQUIRED)

## 6) TensorRT
# 不要再把 TensorRT_LIBRARIES 设置成目录，而是后面用 link_directories 指定目录
set(TENSORRT_DIR /home/pswaction/TensorRT-10.10.0.31)

# realsense
set(realsense2_DIR /usr/share/realsense2)
find_package(realsense2 REQUIRED)

## 7) MVSDK
# 假设本地路径 /home/action/MVSDK/lib 里含有 libMVSDK.so

# =========================================
# 告诉编译器在哪些目录可以找到 .so 库文件
# =========================================
#link_directories(
#  ${TENSORRT_DIR}/targets/x86_64-linux-gnu/lib
#  /home/action/linuxSDK_V2.1.0.37/lib/x64
#)

link_libraries(
        /home/pswaction/MindvisionSDK/lib/x64/libMVSDK.so
)

set(CUDA_LIBRARY_DIRS /usr/local/cuda-11.8/targets/x86_64-linux/include/)
link_directories(${CUDA_LIBRARY_DIRS})

# =========================================
# 头文件
# =========================================
include_directories(
  ${CUDA_INCLUDE_DIRS}
  ${CUDA_TOOLKIT_INCLUDE}
  ${realsense2_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${Eigen3_INCLUDE_DIRS}
  ${TENSORRT_DIR}/include
  # MVSDK 头文件所在位置(如果有需要)
  # /home/action/MVSDK/include
  
  # 你的包内头文件
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/include/MVSdk

  # 其他 ROS 头文件(一般包含在 /opt/ros/... 里)
#  /opt/ros/humble/include/
#  /opt/ros/humble/include/message_filters
#  /opt/ros/humble/include/pcl_msgs
)

if(CUDA_TOOLKIT_INCLUDE)
  add_compile_options(-I${CUDA_TOOLKIT_INCLUDE})
endif()

# =========================================
# 源文件
# =========================================
#file(GLOB SOURCE_LIST "${CMAKE_SOURCE_DIR}/src/*.cpp")

# add_executable(binocular_camera src/frecord.cpp ${SOURCE_LIST})

add_executable(binocular_camera
        src/main.cpp
        src/actCamera.cpp
        src/keyboard.cpp
        src/frecord.cpp
        src/depth_calculating.cpp
        src/yolov8.cpp
        src/ffs_engine.cpp
        src/speed_calculating.cpp
        src/coordinate_transformation.cpp
        src/serial.cpp
        src/yolo.cpp
        src/gpuBuffer.cpp
        src/keyboardGpu.cpp
)


# =========================================
# 需要链接的库
# =========================================
# 1) 常见的 CUDA / TensorRT 库
#    你要确认在上面 link_directories() 的路径中，确实有
#    libnvinfer.so, libnvinfer_plugin.so, libcudart.so 等。
#    同时检查它们是不是以别的名字出现。
# 2) MVSDK: 确认libMVSDK.so是否真的叫这个名字
# 3) 其他第三方库
target_link_libraries(binocular_camera
  # TensorRT
  nvinfer
  nvinfer_plugin
  cudart

  # 你从 PCL / OpenCV / CUDA / realsense2 里抽象出来的库
  # PCL 一般需要的 ${PCL_LIBRARIES}，OpenCV 用 ${OpenCV_LIBS} 等
  ${OpenCV_LIBS}
  ${PCL_LIBRARIES}
  ${realsense2_LIBRARY}
  
  # MVSDK
  # MVSDK
)

# =========================================
# ROS 2 ament dependencies
# =========================================
#ament_target_dependencies(binocular_camera
#  rclcpp
#  sensor_msgs
#  base_interfaces
#  std_msgs
#  tf2_ros
#  geometry_msgs
#  tf2_geometry_msgs
#)

# =========================================
# 安装
# =========================================
#install(TARGETS
#  binocular_camera
#  DESTINATION lib/${PROJECT_NAME}
#)
#
#ament_package()
