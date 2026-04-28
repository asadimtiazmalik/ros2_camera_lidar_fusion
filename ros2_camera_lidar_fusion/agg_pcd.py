import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
import open3d as o3d
import os
import time

class StaticMapBuilderColored(Node):
    def __init__(self):
        super().__init__('static_map_builder_colored')

        # Subscribe to LiDAR pointcloud
        self.subscription = self.create_subscription(
            PointCloud2,
            '/livox/lidar',  # Change this to your LiDAR topic
            self.pointcloud_callback,
            10
        )

        # Buffer to store points
        self.points_buffer = []

        # How long to aggregate (seconds)
        self.aggregation_duration = 50  # 5 minutes
        self.start_time = time.time()

        # Output folder
        self.output_dir = "static_map_colored"
        os.makedirs(self.output_dir, exist_ok=True)
        self.map_count = 0

        self.get_logger().info("StaticMapBuilderColored started... aggregating clouds.")

    def pointcloud_callback(self, msg):
        # Convert PointCloud2 to numpy array
        pts = self.pointcloud2_to_xyz_array_fast(msg, skip_rate=1)
        if pts is None or pts.shape[0] == 0:
            return
        self.points_buffer.append(pts)

        # Check if aggregation duration reached
        if time.time() - self.start_time >= self.aggregation_duration:
            self.save_static_map()
            # Reset buffer and timer
            self.points_buffer = []
            self.start_time = time.time()

    def save_static_map(self):
        if not self.points_buffer:
            self.get_logger().warn("No points collected in this window.")
            return

        # Merge all collected points
        all_points = np.vstack(self.points_buffer)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(all_points)

        # Voxel downsample to reduce file size
        pcd = pcd.voxel_down_sample(voxel_size=0.05)

        # Color points by Z coordinate (height)
        z = np.asarray(pcd.points)[:, 2]
        z_min, z_max = z.min(), z.max()
        colors = np.zeros((len(z), 3))
        colors[:, 0] = (z - z_min) / (z_max - z_min)  # red channel
        colors[:, 2] = 1.0 - colors[:, 0]             # blue channel
        pcd.colors = o3d.utility.Vector3dVector(colors)

        # Save PCD
        self.map_count += 1
        filename = os.path.join(self.output_dir, f"static_map_colored_{self.map_count}_upd.pcd")
        o3d.io.write_point_cloud(filename, pcd)
        self.get_logger().info(f"Saved aggregated static map: {filename}")

    def pointcloud2_to_xyz_array_fast(self, cloud_msg: PointCloud2, skip_rate: int = 1) -> np.ndarray:

        if cloud_msg.height == 0 or cloud_msg.width == 0:
            return np.zeros((0, 3), dtype=np.float32)

        x_offset = next(f.offset for f in cloud_msg.fields if f.name == 'x')
        y_offset = next(f.offset for f in cloud_msg.fields if f.name == 'y')
        z_offset = next(f.offset for f in cloud_msg.fields if f.name == 'z')

        point_step = cloud_msg.point_step
        data = cloud_msg.data
        n_points = cloud_msg.width * cloud_msg.height

        points = np.empty((n_points, 3), dtype=np.float32)

        for i in range(n_points):
            base = i * point_step
            points[i, 0] = np.frombuffer(data[base + x_offset: base + x_offset + 4], dtype=np.float32)[0]
            points[i, 1] = np.frombuffer(data[base + y_offset: base + y_offset + 4], dtype=np.float32)[0]
            points[i, 2] = np.frombuffer(data[base + z_offset: base + z_offset + 4], dtype=np.float32)[0]

        if skip_rate > 1:
            points = points[::skip_rate]

        return points


def main(args=None):
    rclpy.init(args=args)
    node = StaticMapBuilderColored()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Save final map before shutdown
        if node.points_buffer:
            node.save_static_map()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
