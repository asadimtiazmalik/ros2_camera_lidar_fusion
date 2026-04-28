#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import cv2
from cv_bridge import CvBridge
import time

class CameraRecorder(Node):
    def __init__(self):
        super().__init__('camera_recorder')

        # Parameters
        self.topic_name = '/camera/image_raw'
        self.output_file = 'camera_recording.mp4'
        self.record_duration = 30  # seconds

        # OpenCV VideoWriter setup
        self.bridge = CvBridge()
        self.video_writer = None
        self.start_time = None

        # Subscribe to camera topic
        self.subscription = self.create_subscription(
            Image,
            self.topic_name,
            self.image_callback,
            10
        )

        self.get_logger().info(f"Recording from {self.topic_name} for {self.record_duration} seconds...")

    def image_callback(self, msg):
        # Convert ROS Image to OpenCV Image
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # Initialize VideoWriter on first frame
        if self.video_writer is None:
            height, width, _ = cv_image.shape
            fps = 30  # Adjust if you know the camera's FPS
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(self.output_file, fourcc, fps, (width, height))
            self.start_time = time.time()
            self.get_logger().info(f"Started recording to {self.output_file}.")

        # Write frame to video
        self.video_writer.write(cv_image)

        # Stop recording after the duration
        if time.time() - self.start_time >= self.record_duration:
            self.get_logger().info("Finished recording 1 minute of video.")
            self.video_writer.release()
            self.video_writer = None
            # Optionally, shut down node after recording
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = CameraRecorder()
    rclpy.spin(node)
    # Cleanup
    if node.video_writer is not None:
        node.video_writer.release()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()