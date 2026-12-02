cmake_minimum_required(VERSION 3.10)
project(Stage2AI)
# 默认开启 O3 极限优化
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# 1. 寻找 OpenCV
find_package(OpenCV REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(include)

# 2. 配置 ONNX Runtime 路径
set(ORT_DIR "$ENV{HOME}/onnxruntime")
include_directories(${ORT_DIR}/include)
link_directories(${ORT_DIR}/lib)

# 3. 配置 CUDA 和 TensorRT 路径
include_directories(/usr/local/cuda/include) # 告诉编译器 CUDA 头文件在哪
link_directories(/usr/local/cuda/lib64)
set(TRT_DIR "$ENV{HOME}/TensorRT")
include_directories(${TRT_DIR}/include)
link_directories(${TRT_DIR}/lib)

# 4. 编译原来的 ONNX 项目（用 main.cpp）
# add_executable(ai_demo src/main.cpp src/yolo_detector.cpp)
# target_link_libraries(ai_demo ${OpenCV_LIBS} onnxruntime)

# 5. 编译新的 TensorRT 测试项目（用 trt_main.cpp）
#add_executable(trt_demo src/trt_main.cpp src/trt_detector.cpp)
#target_link_libraries(trt_demo ${OpenCV_LIBS} nvinfer cudart)

# 屏蔽 TensorRT 警告
add_compile_options(-Wno-deprecated-declarations)
add_executable(trt_demo src/main.cpp src/trt_detector.cpp)
target_link_libraries(trt_demo ${OpenCV_LIBS} spdlog::spdlog yaml-cpp nvinfer cudart)