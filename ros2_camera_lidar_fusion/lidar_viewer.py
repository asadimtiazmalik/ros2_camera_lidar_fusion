#!/usr/bin/env python3

import rclpy
import numpy as np
import open3d as o3d
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from collections import deque
from threading import Thread
import time
from sklearn.cluster import DBSCAN
from scipy.spatial import cKDTree

class LidarROIVisualizer(Node):
    def __init__(self):
        super().__init__('lidar_roi_visualizer')

        # ROI parameters from CloudCompare
        self.center = np.array([18.3835, -9.079, 13.7797], dtype=np.float32)
        self.extent = np.array([48.321, 39.836, 34.4705], dtype=np.float32)
        self.half = self.extent / 2.0

        # Rotate the pointcloud by 90 degrees around Y-axis to match CloudCompare view
        theta = np.pi/2

        Ry = np.array([
            [np.cos(theta), 0, np.sin(theta)],
            [0,             1, 0],
            [-np.sin(theta),0, np.cos(theta)]
        ], dtype=np.float32)
        # Screen plane rotation in Z axis
        theta_z = np.pi/2
        Rz = np.array([
            [np.cos(theta_z), -np.sin(theta_z), 0],
            [np.sin(theta_z),  np.cos(theta_z), 0],
            [0,                0,               1]
        ], dtype=np.float32)
        self.R = Rz @ Ry
        self.center = self.center @ self.R.T
        # Point cloud buffer (last N clouds)
        self.point_cloud_buffer = deque(maxlen=5)
        self.current_pc = None

        # Reference cloud (first 5 aggregated frames)
        self.reference_pc = None
        self.reference_set = False
        self.cluster_boxes = []

        # Add the cyclinderical danger zone as a geometry
        radius = 2.1
        height = 29.286
        box_center = np.array([24.1035, 0.658, 14.501], dtype=np.float32)
        self.cylinder = o3d.geometry.TriangleMesh.create_cylinder(
            radius=radius,
            height=height,
            resolution=30
        )

        self.cylinder.paint_uniform_color([0,0,1])  # blue
        # Rotate cylinder around its local center at origin
        cylinder_center = self.cylinder.get_center()
        self.cylinder.rotate(self.R, center=cylinder_center)

        # Translate cylinder to bounding box center
        # Open3D cylinders are created along Z-axis from [-height/2, height/2]
        self.cylinder.translate(box_center - cylinder_center)
        # text_mesh = o3d.t.geometry.TriangleMesh.create_text(
        #     "DANGER",
        #     depth=0.1
        # )
        # text_mesh.translate([
        #     24.1035,
        #     0.658,
        #     14.501 
        # ])
        # Create subscription
        self.subscription = self.create_subscription(
            PointCloud2,
            '/livox/lidar',
            self.lidar_callback,
            10
        )

        self.get_logger().info("Livox LIDAR ROI Visualizer Started")
        self.get_logger().info(f"ROI Center: {self.center}")
        self.get_logger().info(f"ROI Extent: {self.extent}")

        # Start visualization thread
        self.vis_thread = Thread(target=self.visualization_loop, daemon=True)
        self.vis_thread.start()

    def lidar_callback(self, msg: PointCloud2):
        """Process incoming lidar messages"""
        try:
            # Extract points as simple tuples
            points_list = list(point_cloud2.read_points(msg, field_names=("x","y","z"), skip_nans=True))
            if not points_list:
                return

            points = np.array([[p[0], p[1], p[2]] for p in points_list], dtype=np.float32)
            # points = points @ R.T
            points = points @ self.R.T
            

            # Crop points to ROI
            min_bound = self.center - self.half
            max_bound = self.center + self.half
            mask = np.all((points >= min_bound) & (points <= max_bound), axis=1)
            cropped = points[mask]
            # cropped = (R @ cropped.T).T

            if len(cropped) > 0:
                self.current_pc = cropped
                self.point_cloud_buffer.append(cropped)
                # Set reference if first 5 frames collected
                if not self.reference_set and len(self.point_cloud_buffer) == self.point_cloud_buffer.maxlen:
                    self.reference_pc = np.vstack(self.point_cloud_buffer)
                    self.reference_set = True
                    self.get_logger().info(f"Reference point cloud set with {self.reference_pc.shape[0]} points")

                self.get_logger().info(f"Received {points.shape[0]} pts | ROI {cropped.shape[0]} pts")

        except Exception as e:
            self.get_logger().error(f"Error processing point cloud: {str(e)}")

    def visualization_loop(self):
        """Continuous Open3D visualization"""
        vis = o3d.visualization.Visualizer()
        vis.create_window("Livox LIDAR ROI Crop Visualization", width=1200, height=800)
        vis.add_geometry(o3d.geometry.TriangleMesh.create_coordinate_frame(size=5.0))
        vis.add_geometry(self.create_roi_box())
        # vis.add_geometry(self.create_hook_box())
        # Set background to black
        render_opt = vis.get_render_option()
        render_opt.background_color = np.array([0, 0, 0])
        render_opt.point_size = 2.0
        # Camera setup
        ctr = vis.get_view_control()
        ctr.set_lookat(self.center)
        ctr.set_up([0,0,1])
        ctr.set_front([-1,0,0])
        ctr.set_zoom(0.5)

        point_cloud_o3d = None
        last_update = time.time()
        update_interval = 0.05  # 20 FPS updates

        while rclpy.ok():
            current_time = time.time()
            if self.current_pc is not None and (current_time - last_update) > update_interval:
                all_points = np.vstack(self.point_cloud_buffer)

                # Optional: downsample for faster rendering
                pc_o3d_temp = o3d.geometry.PointCloud()
                pc_o3d_temp.points = o3d.utility.Vector3dVector(all_points)
                pc_o3d_temp = pc_o3d_temp.voxel_down_sample(voxel_size=0.03)
                pc_array = np.asarray(pc_o3d_temp.points)
            
                # Inside visualization_loop, replace the color & displacement code:
                if self.reference_set:
                    ref_points = self.reference_pc
                    for box in self.cluster_boxes:
                        vis.remove_geometry(box, reset_bounding_box=False)
                    self.cluster_boxes.clear()
                    # Compute distances using KDTree
                    tree = cKDTree(ref_points)
                    distances, _ = tree.query(pc_array)  # nearest neighbor distance to reference
                    
                    # Threshold to detect moving points
                    move_thresh = 0.5  # meters, adjust for sensitivity
                    moving_mask = distances > move_thresh

                    colors = np.zeros_like(pc_array)
                    colors[:,0] = moving_mask  # red channel for moving points
                    colors[:,1] = ~moving_mask  # green channel for static points
                    colors[:,2] = 0
                    pc_o3d_temp.colors = o3d.utility.Vector3dVector(colors)

                    # Cluster moving points
                    moving_points = pc_array[moving_mask]
                    if len(moving_points) > 0:
                        clustering = DBSCAN(eps=0.5, min_samples=15).fit(moving_points)
                        labels = clustering.labels_
                        unique_labels = set(labels)
                        for lbl in unique_labels:
                            if lbl == -1:
                                continue  # noise
                            cluster_pts = moving_points[labels == lbl]
                            # create small bounding box
                            min_bound = cluster_pts.min(axis=0)
                            max_bound = cluster_pts.max(axis=0)
                            box = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
                                o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)
                            )
                            box.paint_uniform_color([1,0,0])  # red
                            vis.add_geometry(box)
                            self.cluster_boxes.append(box)
                else:
                    # Color all green if no reference yet
                    pc_o3d_temp.colors = o3d.utility.Vector3dVector(np.tile([0,1,0], (len(pc_array),1)))  # all green
                if point_cloud_o3d is None:
                    point_cloud_o3d = pc_o3d_temp
                    # point_cloud_o3d.colors = o3d.utility.Vector3dVector(self.colorize_height(np.asarray(pc_o3d_temp.points)))
                    vis.add_geometry(point_cloud_o3d)
                else:
                    point_cloud_o3d.points = pc_o3d_temp.points
                    point_cloud_o3d.colors = pc_o3d_temp.colors
                    vis.update_geometry(point_cloud_o3d)

                last_update = current_time

            vis.poll_events()
            vis.update_renderer()
            time.sleep(0.005)

    def create_roi_box(self) -> o3d.geometry.LineSet:
        """Create ROI bounding box"""
        min_bound = self.center - self.half
        max_bound = self.center + self.half
        vertices = np.array([
            [min_bound[0], min_bound[1], min_bound[2]],
            [max_bound[0], min_bound[1], min_bound[2]],
            [max_bound[0], max_bound[1], min_bound[2]],
            [min_bound[0], max_bound[1], min_bound[2]],
            [min_bound[0], min_bound[1], max_bound[2]],
            [max_bound[0], min_bound[1], max_bound[2]],
            [max_bound[0], max_bound[1], max_bound[2]],
            [min_bound[0], max_bound[1], max_bound[2]],
        ])
        edges = np.array([
            [0,1],[1,2],[2,3],[3,0],
            [4,5],[5,6],[6,7],[7,4],
            [0,4],[1,5],[2,6],[3,7]
        ])
        box = o3d.geometry.LineSet()
        box.points = o3d.utility.Vector3dVector(vertices)
        box.lines = o3d.utility.Vector2iVector(edges)
        box.colors = o3d.utility.Vector3dVector([[0,1,1] for _ in range(len(edges))])
        return box

    def colorize_height(self, points: np.ndarray) -> np.ndarray:
        """Color points by Z height"""
        if len(points) == 0:
            return np.zeros((0,3))
        z = points[:,2]
        z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
        colors = np.zeros((len(points),3))
        for i, zn in enumerate(z_norm):
            if zn < 0.25:
                colors[i] = [0, zn*4, 1]
            elif zn < 0.5:
                colors[i] = [0,1,1-(zn-0.25)*4]
            elif zn < 0.75:
                colors[i] = [(zn-0.5)*4,1,0]
            else:
                colors[i] = [1,1-(zn-0.75)*4,0]
        return colors
    
    # def create_hook_box(self) -> o3d.geometry.OrientedBoundingBox:
    #     """Create an oriented bounding box around the hook"""
    #     hook_center = np.array([24.1035, 0.658, 14.501], dtype=np.float32)
    #     hook_extent = np.array([2.943, 4.202, 29.286], dtype=np.float32)

    #     # Rotation matrix from your CloudCompare alignment
    #     theta_y = np.pi / 2
    #     Ry = np.array([
    #         [np.cos(theta_y), 0, np.sin(theta_y)],
    #         [0,               1, 0],
    #         [-np.sin(theta_y),0, np.cos(theta_y)]
    #     ], dtype=np.float32)
    #     theta_z = np.pi / 2
    #     Rz = np.array([
    #         [np.cos(theta_z), -np.sin(theta_z), 0],
    #         [np.sin(theta_z),  np.cos(theta_z), 0],
    #         [0,               0,               1]
    #     ], dtype=np.float32)
    #     R = Rz @ Ry

    #     # Create the oriented bounding box
    #     obb = o3d.geometry.OrientedBoundingBox(center=hook_center, R=R, extent=hook_extent)
    #     obb.color = (0, 0, 1)  # blue
    #     return obb

    def create_hook_box(self) -> o3d.geometry.LineSet:
        """Create axis-aligned bounding box around the hook"""
        # Hook bounding box center and dimensions
        hook_center = np.array([24.1035, 0.658, 14.501], dtype=np.float32)
        hook_extent = np.array([2.943, 4.202, 29.286], dtype=np.float32)
        half = hook_extent / 2.0

        # Calculate min/max corners
        min_bound = hook_center - half
        max_bound = hook_center + half

        # Define the 8 vertices of the box
        vertices = np.array([
            [min_bound[0], min_bound[1], min_bound[2]],
            [max_bound[0], min_bound[1], min_bound[2]],
            [max_bound[0], max_bound[1], min_bound[2]],
            [min_bound[0], max_bound[1], min_bound[2]],
            [min_bound[0], min_bound[1], max_bound[2]],
            [max_bound[0], min_bound[1], max_bound[2]],
            [max_bound[0], max_bound[1], max_bound[2]],
            [min_bound[0], max_bound[1], max_bound[2]],
        ])

        # Define edges connecting vertices
        edges = np.array([
            [0,1],[1,2],[2,3],[3,0],
            [4,5],[5,6],[6,7],[7,4],
            [0,4],[1,5],[2,6],[3,7]
        ])

        # Create LineSet for visualization
        box = o3d.geometry.LineSet()
        box.points = o3d.utility.Vector3dVector(vertices)
        box.lines = o3d.utility.Vector2iVector(edges)
        box.colors = o3d.utility.Vector3dVector([[0,0,1] for _ in range(len(edges))])  # blue
        # --- Apply rotation ---
        theta_y = np.pi / 2
        Ry = np.array([
            [np.cos(theta_y), 0, np.sin(theta_y)],
            [0,               1, 0],
            [-np.sin(theta_y),0, np.cos(theta_y)]
        ], dtype=np.float32)
        theta_z = np.pi / 2
        Rz = np.array([
            [np.cos(theta_z), -np.sin(theta_z), 0],
            [np.sin(theta_z),  np.cos(theta_z), 0],
            [0,               0,               1]
        ], dtype=np.float32)
        R = Rz @ Ry

        # Rotate around the box center
        box_center = hook_center
        box.rotate(R, center=box_center)
        return box

def main():
    rclpy.init()
    node = LidarROIVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()