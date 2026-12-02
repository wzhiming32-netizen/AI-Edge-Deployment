#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include "trt_detector.h"

int main() {
    cv::Mat img = cv::imread("../assets/bus.jpg");
    if (img.empty()) return -1;

    // 加载 FP16 引擎
    TRTDetector detector("../models/yolov8n_fp16.engine");

    int loop_count = 100;
    double total_time_ms = 0;
    cv::Mat result;

    for (int i = 0; i < loop_count; ++i) {
        auto start = std::chrono::high_resolution_clock::now();
        result = detector.detect(img); // 调用封装好的类
        auto end = std::chrono::high_resolution_clock::now();
        total_time_ms += std::chrono::duration<double, std::milli>(end - start).count();
    }

    cv::imwrite("result_trt.jpg", result);
    std::cout << "🔥 TensorRT 端到端平均耗时: " << total_time_ms / loop_count << " ms | FPS: " << (1000.0 / (total_time_ms / loop_count)) << std::endl;
    return 0;
}