#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os

class ImageSaver(Node):
    def __init__(self):
        super().__init__('image_saver')

        # Create a directory to save images
        self.save_dir = "src/ros2_camera_lidar_fusion/extracted_images"
        os.makedirs(self.save_dir, exist_ok=True)

        # Initialize variables
        self.bridge = CvBridge()
        self.counter = 0
        self.save_interval = 20  # Save every 20th frame

        # Subscriber
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        self.get_logger().info(f"ImageSaver node started. Saving every {self.save_interval}th image.")

    def image_callback(self, msg):
        self.counter += 1
        if self.counter % self.save_interval == 0:
            # Convert ROS Image message to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Build file path
            filename = os.path.join(self.save_dir, f"frame_{self.counter:06d}.jpg")
            
            # Save image
            cv2.imwrite(filename, cv_image)
            self.get_logger().info(f"Saved: {filename}")

def main(args=None):
    rclpy.init(args=args)
    node = ImageSaver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()