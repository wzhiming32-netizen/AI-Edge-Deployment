#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <opencv2/opencv.hpp>
#include "trt_detector.h"
#include "ament_index_cpp/get_package_share_path.hpp"
#include <std_msgs/msg/string.hpp>

using namespace std::chrono_literals;

class YoloRosNode : public rclcpp::Node {
public:
    YoloRosNode() : Node("yolo_trt_node") {
        // 发布检测结果图
        publisher_ = this->create_publisher<sensor_msgs::msg::Image>("yolo_result_image", 10);
        
        // 订阅相机流话题
        // 将原来的订阅代码替换为：
        rclcpp::QoS qos_profile(1); // 队列长度设为 1，只保留最新帧
        qos_profile.best_effort();  // 如果丢帧，不要重传，直接丢弃
        
        subscription_ = this->create_subscription<sensor_msgs::msg::Image>(
            "camera/image_raw", qos_profile, std::bind(&YoloRosNode::image_callback, this, std::placeholders::_1));
        
        std::string package_path = ament_index_cpp::get_package_share_path("yolo_trt_ros2").string();
        std::string engine_path = package_path + "/models/yolov8n_fp16.engine";
        
        detector_ = std::make_unique<TRTDetector>(engine_path);
        RCLCPP_INFO(this->get_logger(), "🚀 YOLO TensorRT ROS2 节点已启动！等待接收图像流...");
    }

private:
    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg) {
        // 1. 把 ROS 2 的 Image 转成 OpenCV 的 Mat
        cv::Mat img(msg->height, msg->width, CV_8UC3, (void*)msg->data.data());
        //cv::Mat cloned_img = img.clone(); // 必须 clone，否则数据可能被释放

        // 2. 调用 TensorRT 推理
        cv::Mat result_img = detector_->detect(img);  //cloned_img-->img

        // 3. 手工填装 ROS 2 Image 消息并发布
        std_msgs::msg::Header header = msg->header;
        
        sensor_msgs::msg::Image img_msg;
        img_msg.header = header;
        img_msg.height = result_img.rows;
        img_msg.width = result_img.cols;
        img_msg.encoding = "bgr8";
        img_msg.step = result_img.cols * result_img.elemSize();
        img_msg.data.assign(result_img.data, result_img.data + result_img.total() * result_img.elemSize());

        publisher_->publish(img_msg);
        
        // 降频打印日志，避免刷屏
        static int count = 0;
        if (count++ % 30 == 0) {
            RCLCPP_INFO(this->get_logger(), "🔥 已处理并发布一帧检测结果 (累计 %d 帧)", count);
            //cv::imwrite("result_ros.jpg", result_img); // 顺手存一张最新的结果图
            if (count == 1) cv::imwrite("result_ros.jpg", result_img); // 只在第一帧存
        }
    }

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr publisher_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscription_;
    std::unique_ptr<TRTDetector> detector_;
};


int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<YoloRosNode>();
    
    // 使用多线程执行器（释放 CPU 算力）
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
    executor.add_node(node);
    executor.spin();
    
    rclcpp::shutdown();
    return 0;
}