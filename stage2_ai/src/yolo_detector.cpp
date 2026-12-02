#include "yolo_detector.h"
#include <iostream>

const int INPUT_SIZE = 640;
const float CONF_THRESHOLD = 0.45;
const float NMS_THRESHOLD = 0.5;

YoloDetector::YoloDetector(const std::string& model_path) 
    : env(ORT_LOGGING_LEVEL_WARNING, "YOLOv8") {
    
    Ort::SessionOptions session_options;
    OrtCUDAProviderOptions cuda_options;
    cuda_options.device_id = 0;
    try {
        session_options.AppendExecutionProvider_CUDA(cuda_options);
        std::cout << "✅ 成功添加 CUDA 执行器！" << std::endl;
    } catch (const Ort::Exception& e) {
        std::cerr << "⚠️ 添加 CUDA 失败，回退 CPU: " << e.what() << std::endl;
    }
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session = Ort::Session(env, model_path.c_str(), session_options);

    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    input_name_str = input_name.get();
    output_name_str = output_name.get();
}

std::vector<float> YoloDetector::preprocess(const cv::Mat& img, float& scale, int& pad_x, int& pad_y) {
    int img_w = img.cols, img_h = img.rows;
    scale = std::min(INPUT_SIZE / (float)img_w, INPUT_SIZE / (float)img_h);
    int new_w = int(img_w * scale), new_h = int(img_h * scale);
    
    cv::Mat resized; cv::resize(img, resized, cv::Size(new_w, new_h));
    cv::Mat padded(INPUT_SIZE, INPUT_SIZE, CV_8UC3, cv::Scalar(114, 114, 114));
    pad_x = (INPUT_SIZE - new_w) / 2; pad_y = (INPUT_SIZE - new_h) / 2;
    resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));

    cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);
    padded.convertTo(padded, CV_32FC3, 1.0 / 255.0);

    std::vector<float> input_tensor_values(3 * INPUT_SIZE * INPUT_SIZE);
    std::vector<cv::Mat> channels(3);
    cv::split(padded, channels);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input_tensor_values.data() + c * INPUT_SIZE * INPUT_SIZE, channels[c].data, INPUT_SIZE * INPUT_SIZE * sizeof(float));
    }
    return input_tensor_values;
}

cv::Mat YoloDetector::detect(const cv::Mat& img) {
    float scale; int pad_x, pad_y;
    std::vector<float> input_tensor_values = preprocess(img, scale, pad_x, pad_y);
    std::vector<int64_t> input_shape = {1, 3, INPUT_SIZE, INPUT_SIZE};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, input_tensor_values.data(), input_tensor_values.size(), input_shape.data(), input_shape.size());

    const char* input_names[] = {input_name_str.c_str()};
    const char* output_names[] = {output_name_str.c_str()};
    auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

    float* floatarr = output_tensors[0].GetTensorMutableData<float>();
    std::vector<cv::Rect> boxes; std::vector<float> confidences; std::vector<int> class_ids;
    
    int num_anchors = 8400;
    for (int i = 0; i < num_anchors; ++i) {
        float cx = floatarr[0 * num_anchors + i]; float cy = floatarr[1 * num_anchors + i];
        float w  = floatarr[2 * num_anchors + i]; float h  = floatarr[3 * num_anchors + i];
        float max_score = 0; int max_class = -1;
        for (int c = 0; c < 80; ++c) {
            if (floatarr[(4 + c) * num_anchors + i] > max_score) { max_score = floatarr[(4 + c) * num_anchors + i]; max_class = c; }
        }
        if (max_score > CONF_THRESHOLD) {
            float x = (cx - w / 2.0f - pad_x) / scale; float y = (cy - h / 2.0f - pad_y) / scale;
            boxes.push_back(cv::Rect(x, y, w / scale, h / scale)); confidences.push_back(max_score); class_ids.push_back(max_class);
        }
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD, indices);
    cv::Mat result = img.clone();
    for (int idx : indices) {
        cv::rectangle(result, boxes[idx], cv::Scalar(0, 255, 0), 2);
        cv::putText(result, "Class " + std::to_string(class_ids[idx]), cv::Point(boxes[idx].x, boxes[idx].y - 10), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }
    return result;
}