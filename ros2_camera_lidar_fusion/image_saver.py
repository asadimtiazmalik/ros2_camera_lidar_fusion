import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
from datetime import datetime


class ImageSaverNode(Node):
    def __init__(self):
        super().__init__('image_saver_node')
        
        # Create output directory
        self.output_dir = os.path.join(os.getcwd(), 'saved_images')
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            self.get_logger().info(f"Created directory: {self.output_dir}")
        else:
            self.get_logger().info(f"Directory already exists: {self.output_dir}")
        
        # Initialize CvBridge
        self.cv_bridge = CvBridge()
        
        # Counter for saved images
        self.image_count = 0
        self.max_images = 100
        self.save_interval = 10  # Save every 1st frame (adjust this to skip frames if needed)
        self.frame_counter = 0
        
        # Subscribe to the image topic
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )
        self.subscription  # prevent unused variable warning
        self.get_logger().info("Subscribed to /camera/image_raw topic")

    def image_callback(self, msg: Image) -> None:
        try:
            # Check if we've already saved the required number of images
            if self.image_count >= self.max_images:
                self.get_logger().info(f"Saved {self.max_images} images. Stopping image capture.")
                return
            
            # Save every nth frame based on save_interval
            self.frame_counter += 1
            if self.frame_counter % self.save_interval != 0:
                return
            
            # Convert ROS Image message to OpenCV image
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Generate unique filename with timestamp and counter
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = os.path.join(self.output_dir, f"image_{self.image_count:06d}_{timestamp}.png")
            
            # Ensure filename is unique by checking if it already exists
            counter = 0
            base_filename = filename
            while os.path.exists(filename):
                counter += 1
                name_parts = base_filename.rsplit('.', 1)
                filename = f"{name_parts[0]}_dup{counter}.{name_parts[1]}"
            
            # Save the image
            cv2.imwrite(filename, cv_image)
            
            self.image_count += 1
            self.get_logger().info(f"Saved image {self.image_count}/{self.max_images}: {os.path.basename(filename)}")
            
        except Exception as e:
            self.get_logger().error(f"Failed to save image: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = ImageSaverNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f"Shutting down. Total images saved: {node.image_count}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
