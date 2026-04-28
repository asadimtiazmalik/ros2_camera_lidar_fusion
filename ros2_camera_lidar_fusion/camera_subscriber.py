#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker
from std_msgs.msg import Header
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
import open3d as o3d


class LidarROINode(Node):
    def __init__(self):
        super().__init__('lidar_roi_node')

        # --- ROI Definition ---
        self.roi_center = np.array([23.3, 1.26, 3.66])
        self.roi_extent = np.array([27.25699997, 9.37899971, 8.57400036])

        # --- Subscribers ---
        self.lidar_sub = self.create_subscription(PointCloud2, '/livox/lidar', self.lidar_callback, 10)

        # --- Publishers ---
        self.roi_pub = self.create_publisher(PointCloud2, '/lidar/roi_points', 10)
        self.marker_pub = self.create_publisher(Marker, '/lidar/roi_marker', 10)

        self.get_logger().info("✅ Lidar ROI Node started — visualizing ROI in RViz")

    def lidar_callback(self, msg):
        try:
            # Convert ROS PointCloud2 → numpy
            points = np.array([ [p[0], p[1], p[2]] for p in pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True) ], dtype=np.float32)
            if len(points) == 0:
                return

            # Create Open3D point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)

            # Define ROI Bounding Box
            min_bound = self.roi_center - self.roi_extent / 2
            max_bound = self.roi_center + self.roi_extent / 2
            bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
            bbox.color = (1, 0, 0)

            # Crop points inside ROI
            cropped = pcd.crop(bbox)
            roi_points = np.asarray(cropped.points)

            # Publish cropped ROI point cloud
            if roi_points.shape[0] > 0:
                header = Header()
                header.stamp = self.get_clock().now().to_msg()
                header.frame_id = msg.header.frame_id  # Typically 'livox_frame'

                roi_msg = pc2.create_cloud_xyz32(header, roi_points)
                self.roi_pub.publish(roi_msg)

            # Publish ROI marker cube to RViz
            self.publish_roi_marker(msg.header.frame_id)

        except Exception as e:
            self.get_logger().error(f"Error in LiDAR callback: {e}")

    def publish_roi_marker(self, frame_id):
        """Publishes a semi-transparent 3D cube to mark the ROI in RViz."""
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "roi_box"
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD

        marker.pose.position.x = float(self.roi_center[0])
        marker.pose.position.y = float(self.roi_center[1])
        marker.pose.position.z = float(self.roi_center[2])
        marker.scale.x = float(self.roi_extent[0])
        marker.scale.y = float(self.roi_extent[1])
        marker.scale.z = float(self.roi_extent[2])

        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0

        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 0.25  # Transparency

        marker.lifetime.sec = 0  # Persistent
        self.marker_pub.publish(marker)


def main(args=None):
    rclpy.init(args=args)
    node = LidarROINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
