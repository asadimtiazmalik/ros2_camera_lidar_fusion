#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import numpy as np
import open3d as o3d
import hdbscan
import struct

class LidarClusterVisualizer(Node):
    def __init__(self):
        super().__init__("lidar_cluster_visualizer")

        # --- Parameters ---
        self.ground_distance_threshold = 0.03
        self.hdbscan_min_cluster_size = 30
        self.hdbscan_eps = 0.2

        # --- Open3D setup ---
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name="LiDAR RANSAC + HDBSCAN", width=1280, height=720)
        self.geom_added = False

        # --- ROS Subscriber ---
        self.create_subscription(PointCloud2, "/livox/lidar", self.lidar_callback, 10)

        self.get_logger().info("🚀 LiDAR Cluster Visualizer started (listening to /livox/lidar)")

    # -------------------------------------------------------
    def lidar_callback(self, msg):
        points = self.pointcloud2_to_xyz(msg)
        if points is None or len(points) < 100:
            return

        # Create Open3D cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)

        # Step 1: RANSAC — remove ground
        ground, non_ground, plane_model = self.remove_ground_ransac(pcd)

        # Step 2: HDBSCAN — cluster non-ground
        clustered, labels = self.cluster_with_hdbscan(non_ground)

        # Combine
        ground.paint_uniform_color([0.6, 0.6, 0.6])  # gray
        full_pcd = ground + clustered

        # Step 3: Visualize
        if not self.geom_added:
            self.vis.add_geometry(full_pcd)
            self.geom_added = True
        else:
            self.vis.update_geometry(full_pcd)

        self.vis.poll_events()
        self.vis.update_renderer()

    # -------------------------------------------------------
    def remove_ground_ransac(self, pcd):
        plane_model, inliers = pcd.segment_plane(distance_threshold=self.ground_distance_threshold,
                                                 ransac_n=3,
                                                 num_iterations=1000)
        ground = pcd.select_by_index(inliers)
        non_ground = pcd.select_by_index(inliers, invert=True)
        return ground, non_ground, plane_model

    def cluster_with_hdbscan(self, non_ground):
        if len(non_ground.points) < self.hdbscan_min_cluster_size:
            return non_ground, []

        points = np.asarray(non_ground.points)
        clusterer = hdbscan.HDBSCAN(min_cluster_size=self.hdbscan_min_cluster_size,
                                    cluster_selection_epsilon=self.hdbscan_eps)
        labels = clusterer.fit_predict(points)
        unique_labels = np.unique(labels)

        colors = np.zeros((points.shape[0], 3))
        for lbl in unique_labels:
            if lbl == -1:
                colors[labels == lbl] = [0.5, 0.5, 0.5]
            else:
                colors[labels == lbl] = np.random.rand(3)
        non_ground.colors = o3d.utility.Vector3dVector(colors)
        return non_ground, labels

    def pointcloud2_to_xyz(self, cloud_msg):
        """Converts PointCloud2 → Nx3 numpy array."""
        fmt = "<fff"  # 3 floats for x,y,z
        step = cloud_msg.point_step
        n_points = len(cloud_msg.data) // step
        points = []
        for i in range(n_points):
            x, y, z = struct.unpack_from(fmt, cloud_msg.data, i * step)
            if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
                points.append((x, y, z))
        return np.array(points, dtype=np.float32)

    def destroy_node(self):
        super().destroy_node()
        self.vis.destroy_window()

# -------------------------------------------------------
def main(args=None):
    rclpy.init(args=args)
    node = LidarClusterVisualizer()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            node.vis.poll_events()
            node.vis.update_renderer()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
