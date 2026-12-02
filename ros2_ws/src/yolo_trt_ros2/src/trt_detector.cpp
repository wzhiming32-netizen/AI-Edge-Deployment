#include "trt_detector.h"
#include <iostream>
#include <fstream>

// 日志类
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {}
} gLogger;

TRTDetector::TRTDetector(const std::string& engine_path) {
    std::ifstream file(engine_path, std::ios::binary);
    file.seekg(0, file.end); size_t size = file.tellg(); file.seekg(0, file.beg);
    std::vector<char> engine_data(size); file.read(engine_data.data(), size); file.close();

    runtime = nvinfer1::createInferRuntime(gLogger);
    engine = runtime->deserializeCudaEngine(engine_data.data(), size);
    context = engine->createExecutionContext();

    cudaMalloc(&buffers[0], 1 * 3 * INPUT_SIZE * INPUT_SIZE * sizeof(float));
    cudaMalloc(&buffers[1], 1 * 84 * 8400 * sizeof(float));
    cudaStreamCreate(&stream);

    context->setTensorAddress(engine->getIOTensorName(0), buffers[0]);
    context->setTensorAddress(engine->getIOTensorName(1), buffers[1]);
}

TRTDetector::~TRTDetector() {
    cudaStreamDestroy(stream);
    cudaFree(buffers[0]); cudaFree(buffers[1]);
    delete context; delete engine; delete runtime;
}

cv::Mat TRTDetector::detect(const cv::Mat& img) {
    // 1. 预处理 (完整拷贝你刚才的 Letterbox 和 HWC->CHW)
    int img_w = img.cols, img_h = img.rows;
    float scale = std::min(INPUT_SIZE / (float)img_w, INPUT_SIZE / (float)img_h);
    int new_w = int(img_w * scale), new_h = int(img_h * scale);
    cv::Mat resized; cv::resize(img, resized, cv::Size(new_w, new_h));
    cv::Mat padded(INPUT_SIZE, INPUT_SIZE, CV_8UC3, cv::Scalar(114, 114, 114));
    int pad_x = (INPUT_SIZE - new_w) / 2, pad_y = (INPUT_SIZE - new_h) / 2;
    resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));
    cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);
    padded.convertTo(padded, CV_32FC3, 1.0 / 255.0);

    std::vector<float> input_data(3 * INPUT_SIZE * INPUT_SIZE);
    std::vector<cv::Mat> channels(3);
    cv::split(padded, channels);
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input_data.data() + c * INPUT_SIZE * INPUT_SIZE, channels[c].data, INPUT_SIZE * INPUT_SIZE * sizeof(float));
    }

    // 2. 推理
    std::vector<float> output_data(1 * 84 * 8400);
    cudaMemcpyAsync(buffers[0], input_data.data(), input_data.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
    context->enqueueV3(stream);
    cudaMemcpyAsync(output_data.data(), buffers[1], output_data.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    // 3. 后处理 (完整拷贝你刚才的张量解析、NMS 和画框)
    std::vector<cv::Rect> boxes; std::vector<float> confidences; std::vector<int> class_ids;
    int num_anchors = 8400;
    for (int i = 0; i < num_anchors; ++i) {
        float cx = output_data[0 * num_anchors + i], cy = output_data[1 * num_anchors + i];
        float w  = output_data[2 * num_anchors + i], h  = output_data[3 * num_anchors + i];
        float max_score = 0; int max_class = -1;
        for (int c = 0; c < 80; ++c) {
            if (output_data[(4 + c) * num_anchors + i] > max_score) {
                max_score = output_data[(4 + c) * num_anchors + i];
                max_class = c;
            }
        }
        if (max_score > CONF_THRESHOLD) {
            float x = (cx - w / 2.0f - pad_x) / scale;
            float y = (cy - h / 2.0f - pad_y) / scale;
            boxes.push_back(cv::Rect(x, y, w / scale, h / scale));
            confidences.push_back(max_score); class_ids.push_back(max_class);
        }
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD, indices);

    cv::Mat result = img.clone();
    for (int idx : indices) {
        cv::rectangle(result, boxes[idx], cv::Scalar(0, 255, 0), 2);
        std::string label = "Class " + std::to_string(class_ids[idx]);
        cv::putText(result, label, cv::Point(boxes[idx].x, boxes[idx].y - 10), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }
    return result;
}