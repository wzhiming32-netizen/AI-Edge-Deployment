// #include <iostream>
// #include <chrono>
// #include <opencv2/opencv.hpp>
// #include "yolo_detector.h"

// int main() {
//     cv::Mat img = cv::imread("../assets/bus.jpg");
//     if (img.empty()) return -1;

//     YoloDetector detector("../models/yolov8n.onnx");

//     int loop_count = 100;
//     double total_time_ms = 0;
//     cv::Mat result;

//     for (int i = 0; i < loop_count; ++i) {
//         auto start = std::chrono::high_resolution_clock::now();
//         result = detector.detect(img);
//         auto end = std::chrono::high_resolution_clock::now();
//         total_time_ms += std::chrono::duration<double, std::milli>(end - start).count();
//     }

//     cv::imwrite("result.jpg", result);
//     double avg_time = total_time_ms / loop_count;
//     std::cout << "🔥 平均耗时: " << avg_time << " ms | FPS: " << (1000.0 / avg_time) << std::endl;
//     return 0;
// }
#include <filesystem> // 引入文件系统库，用于检测路径
#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include "trt_detector.h"
#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

int main() {
    // 1. 初始化日志格式 (带时间戳、日志级别、线程ID)
    spdlog::set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [thread %t] %v");
    spdlog::info("=== 开始 YOLOv8 TensorRT 部署实战 ===");

    // 2. 读取配置文件 (自动适配本地 build 和 Docker 环境)
    std::string config_path = "../config.yaml";
    if (!std::filesystem::exists(config_path)) {
        config_path = "config.yaml"; // Docker 环境下的路径（在 /app 目录下）
    }

    YAML::Node config;
    try {
        config = YAML::LoadFile(config_path);
    } catch (const std::exception& e) {
        spdlog::error("读取 config.yaml 失败: {}", e.what());
        return -1;
    }

    // 动态生成前缀：如果在 build 目录，前缀是 "../"；如果在 Docker 根目录，前缀是空 ""
    std::string prefix = "";
    if (config_path == "../config.yaml") {
        prefix = "../";
    }

    // 拼接模型和图片路径
    std::string engine_path = prefix + config["model"]["engine_path"].as<std::string>();
    std::string image_path = prefix + config["input"]["image_path"].as<std::string>();
    
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        spdlog::error("图片读取失败！请检查路径: {}", image_path);
        return -1;
    }

    // 3. 初始化推理引擎
    spdlog::info("正在加载模型: {}", engine_path);
    TRTDetector detector(engine_path);

    // 4. 性能测试
    int loop_count = 100;
    double total_time_ms = 0;
    cv::Mat result;

    spdlog::info("开始推理测试，共 {} 次...", loop_count);

    for (int i = 0; i < loop_count; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        result = detector.detect(img);
        auto end = std::chrono::high_resolution_clock::now();
        total_time_ms += std::chrono::duration<double, std::milli>(end - start).count();
    }

    cv::imwrite("result_trt.jpg", result);
    double avg_time = total_time_ms / loop_count;
    
    // 用不同颜色的日志级别输出结果
    spdlog::warn("🔥 TensorRT 端到端平均耗时: {:.2f} ms | FPS: {:.2f}", avg_time, (1000.0 / avg_time));
    spdlog::info("✅ 推理完成！已保存至 result_trt.jpg");

    return 0;
}