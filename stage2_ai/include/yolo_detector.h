#pragma once
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

class YoloDetector {
public:
    YoloDetector(const std::string& model_path);
    // 返回处理好的图片
    cv::Mat detect(const cv::Mat& img);

private:
    // 预处理
    std::vector<float> preprocess(const cv::Mat& img, float& scale, int& pad_x, int& pad_y);
    // 后处理
    void postprocess(float* output_data, int img_w, int img_h, float scale, int pad_x, int pad_y,
                     std::vector<cv::Rect>& boxes, std::vector<float>& confidences, std::vector<int>& class_ids);
    
    Ort::Env env;
    Ort::Session session{nullptr};
    Ort::AllocatorWithDefaultOptions allocator;
    std::string input_name_str;
    std::string output_name_str;
};