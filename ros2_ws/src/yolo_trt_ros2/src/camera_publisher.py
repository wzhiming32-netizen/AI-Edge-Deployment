#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
from ament_index_python.packages import get_package_share_directory

class CameraPublisher(Node):
    def __init__(self):
        super().__init__('camera_publisher')
        self.publisher_ = self.create_publisher(Image,'camera/image_raw',10)
        self.timer = self.create_timer(1.0 / 30.0,self.timer_callback)  #30 FPS
        self.bridge = CvBridge()

        #读取图片
        pkg_path = get_package_share_directory('yolo_trt_ros2')
        img_path = os.path.join(pkg_path,'assets','bus.jpg')
        self.img = cv2.imread(img_path)
        if self.img is None:
            self.get_logger().error(f"无法读取图片:{img_path}")

        self.get_logger().info('模拟相机节点已启动，开始发布图像...')

    def timer_callback(self):
        if self.img is not None:
            msg = self.bridge.cv2_to_imgmsg(self.img,encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = CameraPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()