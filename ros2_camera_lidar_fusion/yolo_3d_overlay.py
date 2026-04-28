#!/usr/bin/env python3
import os
import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from visualization_msgs.msg import Marker, MarkerArray
from cv_bridge import CvBridge
from ultralytics import YOLO
import open3d as o3d
from std_msgs.msg import ColorRGBA
from collections import deque

from lidar_camera_projection import load_extrinsic_matrix, load_camera_calibration, pointcloud2_to_xyz_array_fast
from ros2_camera_lidar_fusion.read_yaml import extract_configuration


class YoloLidarCraneROI(Node):
    def __init__(self):
        super().__init__("yolo_lidar_crane_roi_node")

        config_file = extract_configuration()
        if config_file is None:
            print("FATAL: Failed to load configuration via extract_configuration().")
            raise RuntimeError("Configuration not found.")

        # config paths
        # pkg_src_cfg = os.path.join(os.getcwd(), "src", "ros2_camera_lidar_fusion", "config")
        # pkg_share_cfg = os.path.join(
        #     os.getenv("COLCON_PREFIX_PATH", "/ros2_ws/install"),
        #     "ros2_camera_lidar_fusion",
        #     "share",
        #     "ros2_camera_lidar_fusion",
        #     "config"
        # )
        # cfg_folder = pkg_src_cfg if os.path.exists(pkg_src_cfg) else pkg_share_cfg
        cfg_folder = "/ros2_ws/src/ros2_camera_lidar_fusion/config"
        extrinsic_path = os.path.join(cfg_folder, "camera_extrinsic_calibration.yaml")
        camera_yaml = os.path.join(cfg_folder, "camera_intrinsic_calibration.yaml")
        if not os.path.exists(extrinsic_path) or not os.path.exists(camera_yaml):
            print(f"FATAL: Missing calibration YAMLs at {cfg_folder}")
            raise FileNotFoundError("Calibration files not found.")
        self.pub_stacked_cloud = self.create_publisher(
            PointCloud2,
            "/stacked_lidar_cloud",
            10
        )

        self.T_lidar_to_cam = load_extrinsic_matrix(extrinsic_path)
        self.T_cam_to_lidar = np.linalg.inv(self.T_lidar_to_cam)
        self.camera_matrix, self.dist_coeffs = load_camera_calibration(camera_yaml)

        lidar_topic = config_file['lidar']['lidar_topic']
        image_topic = config_file['camera']['projected_topic']
        self.lidar_frame = config_file['lidar'].get('frame_id', 'livox_frame')

        model_path = os.path.join("src", "crane_upd.pt")
        self.model = YOLO(model_path)
        print(f"DEBUG: Loaded YOLO classes: {self.model.names}")

        # params
        self.PIXEL_MARGIN = 5
        self.RANSAC_DISTANCE_THRESHOLD = 0.03
        self.DBSCAN_EPS = 0.5
        self.DBSCAN_MIN_POINTS = 30
        self.DANGER_DISTANCE = 5.0
        self.CRANE_MIN_POINTS = 200

        # ROS interfaces
        self.bridge = CvBridge()
        self.sub_image = self.create_subscription(Image, image_topic, self.image_callback, 10)
        self.sub_lidar = self.create_subscription(PointCloud2, lidar_topic, self.lidar_callback, 10)
        self.pub_overlay = self.create_publisher(Image, "/camera/yolo_3d_overlay", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/crane_bounding_boxes", 10)

        self.cloud_buffer = deque(maxlen=5)
        self._marker_id = 0

        print("DEBUG: YOLO-LiDAR Crane ROI node initialized.")

    def lidar_callback(self, msg: PointCloud2):
        self.cloud_buffer.append(msg)
        print(f"DEBUG: Cloud buffer size = {len(self.cloud_buffer)}")

    def _class_key(self, cls_raw: str) -> str:
        if cls_raw is None:
            return ""
        cn = cls_raw.lower()
        if "person" in cn or "worker" in cn:
            return "worker"
        if "crane" in cn or "hanging" in cn or "static crane" in cn:
            return "crane"
        return cn

    def _distance_between_boxes(self, box1, box2):
        try:
            pts1 = np.asarray(box1.get_box_points())
            pts2 = np.asarray(box2.get_box_points())
        except Exception as e:
            try:
                c1 = np.asarray(box1.center).reshape(1,3)
                c2 = np.asarray(box2.center).reshape(1,3)
                return float(np.linalg.norm(c1 - c2))
            except Exception:
                print(f"WARNING: _distance_between_boxes fallback failed: {e}")
                return float(np.inf)
        dists = np.linalg.norm(pts1[:,None,:] - pts2[None,:,:], axis=2)
        return float(np.min(dists))

    def image_callback(self, img_msg: Image):
        if len(self.cloud_buffer) < 5:
            print("DEBUG: Waiting for 5 LiDAR frames...")
            return

        # Convert and stack
        all_points = []

        for cloud_msg in self.cloud_buffer:
            pts = pointcloud2_to_xyz_array_fast(cloud_msg, skip_rate=1)
            if pts.shape[0] > 0:
                all_points.append(pts)

        if len(all_points) == 0:
            print("DEBUG: No valid points in buffer")
            return

        pts_lidar = np.vstack(all_points)
        print(f"DEBUG: Aggregated cloud size: {pts_lidar.shape[0]}")
        # self.publish_stacked_cloud(pts_lidar)

        frame = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        h, w = frame.shape[:2]

        # YOLO detection
        results = self.model(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_idx = int(box.cls[0])
            cls_name = self.model.names[cls_idx]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            det = {"class_name": cls_name, "conf": conf, "bbox": (x1, y1, x2, y2)}
            det["class_key"] = self._class_key(cls_name)
            detections.append(det)
            print(f"DEBUG: YOLO detected {cls_name} ({conf:.2f}) at [{x1},{y1},{x2},{y2}]")

            color = (0,255,0) if "worker" in cls_name.lower() else (0,255,255)
            cv2.rectangle(frame, (x1,y1),(x2,y2), color, 2)

        # LiDAR -> camera
        print(f"DEBUG: LiDAR cloud points count: {pts_lidar.shape[0]}")
        if pts_lidar.shape[0] == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))
            return

        ones = np.ones((pts_lidar.shape[0],1))
        pts_lidar_h = np.hstack((pts_lidar.astype(np.float64), ones))
        pts_cam_h = (self.T_lidar_to_cam @ pts_lidar_h.T).T
        pts_cam = pts_cam_h[:, :3]

        mask_front = pts_cam[:,2] > 0.05
        idxs_front = np.nonzero(mask_front)[0]
        print(f"DEBUG: {len(idxs_front)} LiDAR points in front of camera")
        if idxs_front.size == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))
            return
        pts_cam_front = pts_cam[mask_front]

        rvec = np.zeros((3,1)); tvec = np.zeros((3,1))
        imgpts, _ = cv2.projectPoints(pts_cam_front.astype(np.float64), rvec, tvec, self.camera_matrix, self.dist_coeffs)
        imgpts = imgpts.reshape(-1,2)
        print(f"DEBUG: Projected {imgpts.shape[0]} points onto image plane")

        # Ground removal
        pcd = o3d.geometry.PointCloud(); pcd.points = o3d.utility.Vector3dVector(pts_cam_front)
        try:
            plane_model, inliers = pcd.segment_plane(distance_threshold=self.RANSAC_DISTANCE_THRESHOLD,
                                                     ransac_n=3, num_iterations=1000)
            print(f"DEBUG: RANSAC found {len(inliers)} ground points")
        except Exception as e:
            print(f"WARNING: RANSAC failed: {e}")
            inliers = []

        ground_mask_local = np.zeros(pts_cam_front.shape[0], dtype=bool)
        if len(inliers) > 0:
            ground_mask_local[inliers] = True
        non_ground_mask_local = ~ground_mask_local
        non_ground_pts_cam = pts_cam_front[non_ground_mask_local]
        non_ground_imgpts = imgpts[non_ground_mask_local]
        non_ground_idx_global = idxs_front[non_ground_mask_local]

        # DBSCAN clustering
        labels = np.array([-1]*len(non_ground_pts_cam))
        if non_ground_pts_cam.shape[0] >= self.DBSCAN_MIN_POINTS:
            non_ground_pcd = o3d.geometry.PointCloud(); non_ground_pcd.points = o3d.utility.Vector3dVector(non_ground_pts_cam)
            labels = np.array(non_ground_pcd.cluster_dbscan(eps=self.DBSCAN_EPS, min_points=self.DBSCAN_MIN_POINTS, print_progress=False))
            print(f"DEBUG: DBSCAN found {len(np.unique(labels))} clusters")

        # Markers
        marker_array = MarkerArray()
        self._marker_id = 0
        class_centroids_lidar = {}
        crane_roi_centroids_lidar = []

        # Process detections -> 3D boxes
        for det in detections:
            x1,y1,x2,y2 = det["bbox"]
            cls = det["class_name"]
            cls_key = det.get("class_key", self._class_key(cls))

            mask_in = (non_ground_imgpts[:,0] >= x1 - self.PIXEL_MARGIN) & \
                      (non_ground_imgpts[:,0] <= x2 + self.PIXEL_MARGIN) & \
                      (non_ground_imgpts[:,1] >= y1 - self.PIXEL_MARGIN) & \
                      (non_ground_imgpts[:,1] <= y2 + self.PIXEL_MARGIN)

            if np.sum(mask_in) == 0:
                mask_in_all = (imgpts[:,0] >= x1 - self.PIXEL_MARGIN) & (imgpts[:,0] <= x2 + self.PIXEL_MARGIN) & \
                              (imgpts[:,1] >= y1 - self.PIXEL_MARGIN) & (imgpts[:,1] <= y2 + self.PIXEL_MARGIN)
                idxs_global = idxs_front[mask_in_all]
            else:
                idxs_global = non_ground_idx_global[mask_in]

            if idxs_global.size == 0:
                print(f"DEBUG: No LiDAR points associated with {cls} box")
                continue

            pts_lidar_for_det = pts_lidar[idxs_global]
            centroid_lidar = np.median(pts_lidar_for_det, axis=0)
            print(f"DEBUG: {cls} 3D centroid: {centroid_lidar}")
            class_centroids_lidar.setdefault(cls_key, []).append(centroid_lidar)

            # Create OBB
            pc_tmp = o3d.geometry.PointCloud(); pc_tmp.points = o3d.utility.Vector3dVector(pts_lidar_for_det)
            try:
                obb = pc_tmp.get_oriented_bounding_box()
                det["box_lidar"] = obb
                marker_array.markers.append(self._obb_to_marker(obb, self.lidar_frame, cls, self._marker_id))
                self._marker_id += 1
            except Exception as e:
                aabb = pc_tmp.get_axis_aligned_bounding_box()
                det["box_lidar"] = aabb
                marker_array.markers.append(self._aabb_to_marker(aabb, self.lidar_frame, cls, self._marker_id))
                self._marker_id += 1

        # Compute approximate depth scale for pixels using projected LiDAR
        depth_scale_map = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)
        for idx, pt in enumerate(imgpts):
            x, y = int(pt[0]), int(pt[1])
            if 0 <= x < w and 0 <= y < h:
                depth_scale_map[y, x] = pts_cam_front[idx, 2]  # Z in camera frame

        # Compute distances and danger using pixel distance scaled by relative depth
        danger_flag = False
        worker_boxes = [d for d in detections if d.get("class_key") == "worker"]
        crane_boxes = [d for d in detections if d.get("class_key") == "crane"]

        for wdet in worker_boxes:
            x1w, y1w, x2w, y2w = wdet["bbox"]
            # Compute average depth of worker box
            mask_w = np.zeros_like(depth_scale_map, dtype=bool)
            mask_w[y1w:y2w, x1w:x2w] = True
            z_worker = np.mean(depth_scale_map[mask_w]) if np.any(mask_w) else None

            for cdet in crane_boxes:
                x1c, y1c, x2c, y2c = cdet["bbox"]
                mask_c = np.zeros_like(depth_scale_map, dtype=bool)
                mask_c[y1c:y2c, x1c:x2c] = True
                z_crane = np.mean(depth_scale_map[mask_c]) if np.any(mask_c) else None

                # Pixel distance between centers
                px_dist = self._distance_between_boxes_2d(wdet["bbox"], cdet["bbox"])

                # Scale pixel distance using average depth
                if z_worker is not None and z_crane is not None:
                    avg_depth = (z_worker + z_crane) / 2
                    approx_m_dist = px_dist * (avg_depth / 500.0)  # 500 px ~ 1 meter at reference
                    print(f"DEBUG: worker-crane approx distance: {approx_m_dist:.2f} m (px {px_dist:.1f}, depth {avg_depth:.2f})")
                else:
                    approx_m_dist = px_dist  # fallback
                    print(f"DEBUG: worker-crane px distance fallback: {px_dist:.2f}")

                # Danger zone in pixels (250 px)
                if px_dist < 360:
                    danger_flag = True
                    print(f"DEBUG: Danger! Worker within threshold of crane (px_dist {px_dist:.1f}, approx_m {approx_m_dist:.2f})")
                    break
            if danger_flag:
                break

        if danger_flag:
            cv2.putText(frame, f"⚠️ DANGER: Worker within {int(self.DANGER_DISTANCE)}m of Crane ROI ⚠️",
                        (50, int(h*0.1)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)

        self.pub_markers.publish(marker_array)
        out_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out_msg.header = img_msg.header
        self.pub_overlay.publish(out_msg)
        print("DEBUG: Published annotated frame and markers")

    def _aabb_to_marker(self, aabb: o3d.geometry.AxisAlignedBoundingBox, frame_id: str, cls_name: str, marker_id: int) -> Marker:
        center = aabb.get_center()
        extent = aabb.get_extent()
        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "yolo_crane_boxes"
        m.id = marker_id
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(center[0]), float(center[1]), float(center[2])
        m.pose.orientation.x = 0.0; m.pose.orientation.y = 0.0; m.pose.orientation.z = 0.0; m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = float(extent[0]), float(extent[1]), float(extent[2])
        m.color = self._color_for_class(cls_name)
        m.lifetime = rclpy.duration.Duration(seconds=0).to_msg()
        return m

    def _obb_to_marker(self, obb: o3d.geometry.OrientedBoundingBox, frame_id: str, cls_name: str, marker_id: int) -> Marker:
        center = obb.center
        R = obb.R
        extent = obb.extent
        try:
            rvec, _ = cv2.Rodrigues(R.astype(np.float64))
            angle = np.linalg.norm(rvec)
            if angle == 0:
                qx = qy = qz = 0.0; qw = 1.0
            else:
                axis = rvec.flatten() / angle
                qw = math.cos(angle/2.0)
                qx, qy, qz = (axis * math.sin(angle/2.0)).tolist()
        except Exception:
            qx = qy = qz = 0.0; qw = 1.0

        m = Marker()
        m.header.frame_id = frame_id
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "yolo_crane_boxes"
        m.id = marker_id
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(center[0]), float(center[1]), float(center[2])
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = qx, qy, qz, qw
        m.scale.x, m.scale.y, m.scale.z = float(extent[0]), float(extent[1]), float(extent[2])
        m.color = self._color_for_class(cls_name)
        m.lifetime = rclpy.duration.Duration(seconds=0).to_msg()
        return m

    def _color_for_class(self, cls_name):
        color = ColorRGBA()
        if "worker" in cls_name.lower():
            color.r, color.g, color.b, color.a = 0.0, 1.0, 0.0, 0.6
        elif "crane" in cls_name.lower():
            color.r, color.g, color.b, color.a = 1.0, 0.5, 0.0, 0.6
        elif "hanging" in cls_name.lower():
            color.r, color.g, color.b, color.a = 1.0, 1.0, 0.0, 0.6
        else:
            color.r, color.g, color.b, color.a = 0.0, 0.0, 1.0, 0.6
        return color
    def _distance_between_boxes_2d(self, box1, box2):
        """
        Compute Euclidean distance between centers of two 2D boxes in pixels.
        box = (x1, y1, x2, y2)
        """
        x1c = (box1[0] + box1[2]) / 2
        y1c = (box1[1] + box1[3]) / 2
        x2c = (box2[0] + box2[2]) / 2
        y2c = (box2[1] + box2[3]) / 2
        return np.sqrt((x2c - x1c)**2 + (y2c - y1c)**2)
    def publish_stacked_cloud(self, points_np):
        """
        Publish stacked numpy cloud (N,3) as PointCloud2
        """
        if points_np is None or points_np.shape[0] == 0:
            return

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.lidar_frame

        points_list = [tuple(p) for p in points_np.astype(np.float32)]

        cloud_msg = pc2.create_cloud_xyz32(header, points_list)
        self.pub_stacked_cloud.publish(cloud_msg)

        print(f"DEBUG: Published stacked cloud with {points_np.shape[0]} points")


def main(args=None):
    rclpy.init(args=args)
    node = YoloLidarCraneROI()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        print("DEBUG: KeyboardInterrupt, shutting down")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
