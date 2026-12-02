#pragma once
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime_api.h>

class TRTDetector {
public:
    TRTDetector(const std::string& engine_path);
    ~TRTDetector();
    cv::Mat detect(const cv::Mat& img);

private:
    void* buffers[2] = {nullptr, nullptr};
    cudaStream_t stream;
    nvinfer1::IRuntime* runtime = nullptr;
    nvinfer1::ICudaEngine* engine = nullptr;
    nvinfer1::IExecutionContext* context = nullptr;
    
    const int INPUT_SIZE = 640;
    const float CONF_THRESHOLD = 0.45;
    const float NMS_THRESHOLD = 0.5;
};