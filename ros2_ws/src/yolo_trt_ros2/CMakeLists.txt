cmake_minimum_required(VERSION 3.16)
project(yolo_trt_ros2)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  #add_compile_options(-Wall -Wextra -Wpedantic)
  # 屏蔽 TensorRT 内部弃用 API 的警告，以及未使用变量的警告
  add_compile_options(-Wall -Wextra -Wpedantic -Wno-deprecated-declarations -Wno-unused-parameter)
endif()

# 1. 寻找 ROS 2 依赖 (去掉了 cv_bridge)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(OpenCV REQUIRED)

# 2. 配置 TensorRT 和 CUDA 环境
include_directories(/usr/local/cuda/include)
link_directories(/usr/local/cuda/lib64)
set(TRT_DIR "$ENV{HOME}/TensorRT")
include_directories(${TRT_DIR}/include)
link_directories(${TRT_DIR}/lib)

# 包含我们自己的头文件
include_directories(include)
include_directories(${sensor_msgs_INCLUDE_DIRS})

# 3. 编译可执行文件
add_executable(yolo_ros_node 
  src/yolo_ros_node.cpp 
  src/trt_detector.cpp
)

# 4. 链接所有库
target_link_libraries(yolo_ros_node
  rclcpp::rclcpp
  ament_index_cpp::ament_index_cpp
  ${sensor_msgs_LIBRARIES}
  ${OpenCV_LIBS}
  nvinfer
  cudart
)

# 5. 安装
install(TARGETS
  yolo_ros_node
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY models DESTINATION share/${PROJECT_NAME})
install(DIRECTORY assets DESTINATION share/${PROJECT_NAME})

install(PROGRAMS src/camera_publisher.py DESTINATION lib/${PROJECT_NAME})

ament_package()