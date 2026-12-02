# 🚀 YOLOv8 C++ High-Performance Deployment (ONNX Runtime & TensorRT)

本项目是一个基于 C++ 的 YOLOv8 目标检测高性能部署框架。项目打通了从 PyTorch (`.pt`) 到 ONNX (`.onnx`)，再到 TensorRT (`.engine`) 的完整工程链路。

通过对比 ONNX Runtime 与 TensorRT，并引入 CUDA Stream 异步推理、FP16 量化以及页锁定内存（Pinned Memory）优化，最终将端到端推理速度提升至 **192 FPS**，相较于纯 CPU 版本实现了 **24 倍**的性能飞跃。

## 📊 性能测试数据 (NVIDIA GTX 1650 Ti, WSL2)

| 推理框架 / 精度 | 平均耗时 (ms) | 吞吐量 (FPS/QPS) | 备注 |
| :----------------- | :------- | :------- | :----------------- |
| ONNX Runtime (CPU) | 127.5 ms | 7.8 FPS  | 单线程，纯 CPU 计算        |
| ONNX Runtime (GPU) | 36.8 ms  | 27.1 FPS | 开启 CUDAExecutionProvider |
| TensorRT (FP32)    | 5.47 ms  | 182 QPS  | 纯推理，Engine 大小 17.8MB |
| TensorRT (FP16)    | 3.67 ms  | 265 QPS  | 纯推理，Engine 大小 9.8MB  |
| **TensorRT (FP16) 端到端** | **5.18 ms** | **192.7 FPS** | 包含预处理、推理、NMS后处理全流程 |

*(注：GTX 1650 Ti 属图灵架构，不支持 INT8 极致硬件加速，故重点对比 FP32 与 FP16)*

## ✨ 核心特性

- **全链路 C++ 实现**：抛弃 Python 依赖，使用 C++ 完成图像读取、预处理、推理、NMS 后处理和结果可视化。
- **双引擎支持**：同时封装了基于 ONNX Runtime (`YoloDetector`) 和 TensorRT (`TRTDetector`) 的推理类，接口统一。
- **硬核预处理**：手写 Letterbox 算法（等比例缩放+灰边填充），避免直接 Resize 导致图像形变；手写 HWC 转 CHW 内存重排。
- **极致性能优化**：
  - 开启 TensorRT FP16 半精度量化。
  - 使用 `cudaMalloc` 分配显存，`cudaMemcpyAsync` 配合 `cudaStream` 实现异步推理。
  - 引入 `cudaHostAlloc` 页锁定内存（Pinned Memory），极大降低 Host 到 Device 的拷贝延迟。

## 📁 目录结构

```text
stage2_ai/
├── build/                 # 编译输出目录
├── include/               # C++ 头文件
│   ├── trt_detector.h     # TensorRT 推理封装类
│   └── yolo_detector.h    # ONNX Runtime 推理封装类
├── src/                   # 源文件
│   ├── main.cpp           # 测速与运行主函数
│   ├── trt_detector.cpp
│   └── yolo_detector.cpp
├── models/                # 存放模型文件 (需自行导出)
│   ├── yolov8n.onnx
│   ├── yolov8n_fp32.engine
│   └── yolov8n_fp16.engine
├── assets/                # 测试图片
│   └── bus.jpg
├── CMakeLists.txt         # 构建脚本
└── README.md