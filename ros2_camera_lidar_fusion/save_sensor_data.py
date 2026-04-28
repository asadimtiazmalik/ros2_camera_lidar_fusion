#!/usr/bin/env python3

import rclpy, os, cv2, datetime
import numpy as np
from cv_bridge import CvBridge
import open3d as o3d
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from collections import deque
import threading
from time import time as get_time

from ros2_camera_lidar_fusion.read_yaml import extract_configuration

class SaveData(Node):
    def __init__(self):
        super().__init__('save_data_node')
        self.get_logger().info('Save data node has been started')

        config_file = extract_configuration()
        if config_file is None:
            self.get_logger().error("Failed to extract configuration file.")
            return
        
        self.max_file_saved = config_file['general']['max_file_saved']
        self.storage_path = config_file['general']['data_folder']
        self.image_topic = config_file['camera']['image_topic']
        self.lidar_topic = config_file['lidar']['lidar_topic']
        self.keyboard_listener_enabled = config_file['general']['keyboard_listener']
        self.slop = config_file['general']['slop']

        if not os.path.exists(self.storage_path):
            os.makedirs(self.storage_path)
        self.get_logger().warn(f'Data will be saved at {self.storage_path}')
        self.get_logger().info(f'Image topic: {self.image_topic}')
        self.get_logger().info(f'Lidar topic: {self.lidar_topic}')
        self.get_logger().info(f'Slop: {self.slop}')

        # Message queues for manual synchronization
        self.image_queue = deque(maxlen=20)
        self.pointcloud_queue = deque(maxlen=20)
        self.matching_lock = threading.Lock()

        # Direct subscribers with callbacks
        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10
        )
        self.pointcloud_sub = self.create_subscription(
            PointCloud2,
            self.lidar_topic,
            self.pointcloud_callback,
            10
        )

        self.get_logger().info('Image and PointCloud subscribers initialized.')
        self.get_logger().info(f'Using manual synchronization with slop: {self.slop}')

        self.save_data_flag = not self.keyboard_listener_enabled
        if self.keyboard_listener_enabled:
            self.start_keyboard_listener()
        
        # Start synchronization matching thread
        self.start_sync_thread()
        
        # Start clock diagnostics
        self.start_clock_diagnostics()

    def start_keyboard_listener(self):
        """Starts a thread to listen for keyboard events."""
        def listen_for_space():
            while True:
                key = input("Press 'Enter' to save data (keyboard listener enabled): ")
                if key.strip() == '':
                    self.save_data_flag = True
                    self.get_logger().info('Space key pressed, ready to save data')
        thread = threading.Thread(target=listen_for_space, daemon=True)
        thread.start()

    def image_callback(self, image_msg):
        """Callback for image messages."""
        self.get_logger().info(f'✓ IMAGE RECEIVED - Stamp: {image_msg.header.stamp.sec}.{image_msg.header.stamp.nanosec}, Size: {len(image_msg.data)} bytes')
        with self.matching_lock:
            self.image_queue.append(image_msg)

    def start_clock_diagnostics(self):
        """Start thread to diagnose clock issues."""
        import time
        
        def check_clocks():
            time.sleep(3)  # Wait for messages to arrive
            
            with self.matching_lock:
                if len(self.image_queue) > 0 and len(self.pointcloud_queue) > 0:
                    img = self.image_queue[0]
                    pc = self.pointcloud_queue[0]
                    
                    img_time = img.header.stamp.sec + img.header.stamp.nanosec / 1e9
                    pc_time = pc.header.stamp.sec + pc.header.stamp.nanosec / 1e9
                    
                    self.get_logger().warn('=== CLOCK DIAGNOSTICS ===')
                    self.get_logger().warn(f'Image timestamp: {img_time:.6f}')
                    self.get_logger().warn(f'PointCloud timestamp: {pc_time:.6f}')
                    self.get_logger().warn(f'Difference: {abs(img_time - pc_time):.6f} seconds')
                    
                    if abs(img_time - pc_time) > 1000:
                        self.get_logger().error('⚠️  CRITICAL: Sensors using different clock sources!')
                        self.get_logger().error('The image and lidar are publishing with incompatible timestamps.')
                        self.get_logger().error('')
                        self.get_logger().error('SOLUTIONS:')
                        self.get_logger().error('1. Check if use_sim_time is enabled: ros2 param list | grep use_sim_time')
                        self.get_logger().error('2. Ensure all nodes use the same clock (system_time or sim_time)')
                        self.get_logger().error('3. Check lidar driver settings - may need to use system clock')
                        self.get_logger().error('4. Verify ROS_DOMAIN_ID and ROS_SUPER_CLIENT_DOMAIN_ID are consistent')
                        self.get_logger().error('')
                        self.get_logger().error('Suggested fix: Disable or configure use_sim_time consistently across all nodes')
        
        thread = threading.Thread(target=check_clocks, daemon=True)
        thread.start()

    def pointcloud_callback(self, pointcloud_msg):
        """Callback for pointcloud messages."""
        self.get_logger().info(f'✓ POINTCLOUD RECEIVED - Stamp: {pointcloud_msg.header.stamp.sec}.{pointcloud_msg.header.stamp.nanosec}, Points: {pointcloud_msg.width * pointcloud_msg.height}')
        with self.matching_lock:
            self.pointcloud_queue.append(pointcloud_msg)

    def start_sync_thread(self):
        """Start thread to continuously match timestamps."""
        import time
        
        def match_messages():
            self.get_logger().info('✓ Sync thread started - waiting for messages...')
            consecutive_empty = 0
            
            while True:
                try:
                    with self.matching_lock:
                        img_queue_size = len(self.image_queue)
                        pc_queue_size = len(self.pointcloud_queue)
                        
                        if img_queue_size == 0 or pc_queue_size == 0:
                            consecutive_empty += 1
                            if consecutive_empty % 100 == 0:  # Log every 1 second (100 * 0.01s)
                                self.get_logger().info(f'Waiting for messages... Image queue: {img_queue_size}, PointCloud queue: {pc_queue_size}')
                        else:
                            consecutive_empty = 0
                            # Get most recent messages
                            image_msg = self.image_queue[-1]
                            pc_msg = self.pointcloud_queue[-1]
                            
                            # Convert ROS 2 timestamps to seconds
                            img_time = image_msg.header.stamp.sec + image_msg.header.stamp.nanosec / 1e9
                            pc_time = pc_msg.header.stamp.sec + pc_msg.header.stamp.nanosec / 1e9
                            
                            time_diff = abs(img_time - pc_time)
                            
                            self.get_logger().info(f'Time diff: {time_diff:.4f}s (threshold: {self.slop}s)')
                            
                            # If within slop window, process them
                            if time_diff <= self.slop:
                                self.get_logger().info(f'✓✓✓ MESSAGES SYNCHRONIZED! Time diff: {time_diff:.4f}s ✓✓✓')
                                self.synchronize_data(image_msg, pc_msg)
                                # Remove matched messages
                                self.image_queue.popleft()
                                self.pointcloud_queue.popleft()
                    
                    # Sleep briefly to avoid busy waiting (10ms)
                    time.sleep(0.01)
                except Exception as e:
                    self.get_logger().error(f'Error in sync thread: {e}')
                    time.sleep(0.1)
        
        thread = threading.Thread(target=match_messages, daemon=True)
        thread.start()

    def synchronize_data(self, image_msg, pointcloud_msg):
        """Handles synchronized messages and saves data if the flag is set."""
        self.get_logger().info('synchronize_data called - processing messages')
        if self.save_data_flag:
            file_name = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            self.get_logger().info(f'Synchronizing data at {file_name}')
            total_files = len(os.listdir(self.storage_path))
            if total_files < self.max_file_saved:
                self.save_data(image_msg, pointcloud_msg, file_name)
                if self.keyboard_listener_enabled:
                    self.save_data_flag = False
        else:
            self.get_logger().debug('Save data flag is False, skipping save')

    def pointcloud2_to_open3d(self, pointcloud_msg):
        """Converts a PointCloud2 message to an Open3D point cloud."""
        points = []
        for p in point_cloud2.read_points(pointcloud_msg, skip_nans=True):
            points.append([p[0], p[1], p[2]])
        pointcloud = o3d.geometry.PointCloud()
        pointcloud.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float32))
        return pointcloud

    def save_data(self, image_msg, pointcloud_msg, file_name):
        """Saves image and point cloud data to the storage path."""
        bridge = CvBridge()
        image = bridge.imgmsg_to_cv2(image_msg, 'bgr8')
        pointcloud = self.pointcloud2_to_open3d(pointcloud_msg)
        o3d.io.write_point_cloud(f'{self.storage_path}/{file_name}.pcd', pointcloud)
        cv2.imwrite(f'{self.storage_path}/{file_name}.png', image)
        self.get_logger().info(f'Data has been saved at {self.storage_path}/{file_name}.png')


def main(args=None):
    rclpy.init(args=args)
    node = SaveData()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()