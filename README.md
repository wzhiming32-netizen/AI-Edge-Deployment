# AI Edge Deployment: YOLOv8 High-Performance Inference & ROS 2 Integration

本项目是一个面向边缘计算设备的端到端 AI 部署实战工程。实现了从 PyTorch 模型到 TensorRT 极速推理，并集成到 ROS 2 机器人通信网络的完整闭环。

## 📂 项目结构
- `stage2_ai/`：C++ 实现的 YOLOv8 TensorRT 高性能推理引擎（含 Docker 容器化）。
- `ros2_ws/`：基于 ROS 2 的机器人视觉感知节点与并发压测测试。

## 📊 性能测试数据 (NVIDIA GTX 1650 Ti)

### 1. 推理框架性能对比
| 推理框架 / 精度 | 平均耗时 (ms) | 吞吐量 (FPS/QPS) | 备注 |
| :--- | :--- | :--- | :--- |
| ONNX Runtime (CPU) | 127.5 ms | 7.8 FPS | 单线程 |
| ONNX Runtime (GPU) | 36.8 ms | 27.1 FPS | CUDA Provider |
| TensorRT (FP32) | 5.47 ms | 182 QPS | 纯推理，Engine 17.8MB |
| TensorRT (FP16) | 3.67 ms | 265 QPS | 纯推理，Engine 9.8MB |
| **TensorRT (FP16 端到端)** | **9.36 ms** | **106.8 FPS** | 包含预处理、推理、后处理 |
| **Docker 内 TensorRT** | **8.96 ms** | **111.6 FPS** | 容器化一键部署 (TRT 10.7) |

### 2. ROS 2 多路并发压测
- **单路输入**：Python 发图 30 FPS，C++ 节点处理 16 FPS。
- **4路并发输入**：120 FPS 极限灌入。通过配置 `QoS(Best-Effort)` 与 `MultiThreadedExecutor`，实现过期帧丢弃，吞吐量逆势提升至 **44.5 FPS**，系统稳定未崩溃。

## 🛠️ 核心技术点
1. **零拷贝与显存优化**：手写 CUDA Stream 异步推理，引入 `cudaHostAlloc` 页锁定内存降低 H2D 延迟。
2. **手撕前后处理**：手写 Letterbox 预处理、纯 C++ 张量跨步解析（解决乱框 Bug）、NMS 去重。
3. **工程化重构**：引入 `yaml-cpp` 参数解耦、`spdlog` 专业日志系统，面向对象封装 `TRTDetector`。
4. **Docker 容器化**：利用多阶段构建（Multi-stage build）缩小镜像，编写 `run.sh` 实现目标环境自动编译 `.engine` 文件，解决宿主机与容器版本不一致的痛点。
5. **ROS 2 机器人集成**：放弃 `cv_bridge`，直接使用裸指针进行 `cv::Mat` 与 `sensor_msgs::msg::Image` 高效互转。

## 🚀 快速开始
请参考 `stage2_ai/README.md` 与 `ros2_ws/README.md`。