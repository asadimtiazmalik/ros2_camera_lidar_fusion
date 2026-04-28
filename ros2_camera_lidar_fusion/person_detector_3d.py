#!/usr/bin/env python3
"""
Detects people in the camera image and reports their 3D position using LiDAR.

Subscribes:
    /image_raw        sensor_msgs/Image
    /lidar_points     sensor_msgs/PointCloud2

Publishes:
    /person/detections_image    sensor_msgs/Image        annotated frame
    /person/markers             visualization_msgs/MarkerArray   3D boxes in LiDAR frame
"""

import os
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer
from ultralytics import YOLO

from ros2_camera_lidar_fusion.read_yaml import extract_configuration
from ros2_camera_lidar_fusion.lidar_camera_projection import (
    load_extrinsic_matrix, load_camera_calibration, pointcloud2_to_xyz_array_fast
)


YOLO_MODEL      = "yolov8n.pt"   # downloaded automatically on first run
PERSON_CLASS_ID = 0              # COCO class for "person"
CONF_THRESHOLD  = 0.4
BBOX_MARGIN_PX  = 3              # shrink bbox slightly to avoid edge bleed
FG_PERCENTILE   = 0.30           # use nearest 30% of depths as foreground
MIN_POINTS_IN_BOX = 5            # skip detections with too few LiDAR points


class PersonDetector3D(Node):
    def __init__(self):
        super().__init__("person_detector_3d_node")

        cfg = extract_configuration()
        cfg_dir = cfg['general']['config_folder']
        self.T_lidar_to_cam = load_extrinsic_matrix(
            os.path.join(cfg_dir, cfg['general']['camera_extrinsic_calibration'])
        )
        self.camera_matrix, self.dist_coeffs = load_camera_calibration(
            os.path.join(cfg_dir, cfg['general']['camera_intrinsic_calibration'])
        )
        self.lidar_frame = cfg['lidar'].get('frame_id', 'hesai_lidar')

        self.model = YOLO(YOLO_MODEL)
        self.bridge = CvBridge()

        image_topic = cfg['camera']['image_topic']
        lidar_topic = cfg['lidar']['lidar_topic']
        self.img_sub = Subscriber(self, Image, image_topic)
        self.pc_sub  = Subscriber(self, PointCloud2, lidar_topic)
        self.ts = ApproximateTimeSynchronizer(
            [self.img_sub, self.pc_sub], queue_size=10, slop=0.1
        )
        self.ts.registerCallback(self.sync_callback)

        self.pub_image   = self.create_publisher(Image, "/person/detections_image", 1)
        self.pub_markers = self.create_publisher(MarkerArray, "/person/markers", 1)

        self.get_logger().info("Person-3D node ready.")

    # ── helpers ────────────────────────────────────────────────────────────
    def project_to_image(self, pts_lidar):
        """Return (image_points Nx2, pts_cam Nx3, valid_mask of length N)."""
        n = pts_lidar.shape[0]
        ones = np.ones((n, 1), dtype=np.float64)
        pts_h = np.hstack((pts_lidar.astype(np.float64), ones))
        pts_cam = (self.T_lidar_to_cam @ pts_h.T).T[:, :3]

        in_front = (pts_cam[:, 2] > 0.3) & (pts_cam[:, 2] < 30.0)
        if not np.any(in_front):
            return None, None, in_front

        rvec = np.zeros((3, 1))
        tvec = np.zeros((3, 1))
        img_pts, _ = cv2.projectPoints(
            pts_cam[in_front], rvec, tvec, self.camera_matrix, self.dist_coeffs
        )
        img_pts = img_pts.reshape(-1, 2)
        return img_pts, pts_cam[in_front], in_front

    def foreground_depth_and_centroid(self, pts_lidar_in_box, pts_cam_in_box):
        """Return (depth_m, centroid_lidar_xyz) using nearest-percentile points."""
        depths = pts_cam_in_box[:, 2]
        threshold = np.quantile(depths, FG_PERCENTILE)
        fg_mask = depths <= threshold
        fg_pts_lidar = pts_lidar_in_box[fg_mask]
        fg_depths    = depths[fg_mask]
        depth_m = float(np.median(fg_depths))
        centroid = np.median(fg_pts_lidar, axis=0)
        return depth_m, centroid

    # ── main callback ──────────────────────────────────────────────────────
    def sync_callback(self, img_msg, pc_msg):
        if img_msg.width == 0 or img_msg.height == 0 or len(img_msg.data) == 0:
            self.get_logger().warn("Received empty image message, skipping frame.")
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f"cv_bridge failed: {e}")
            return
        if frame is None or frame.size == 0:
            return
        h, w = frame.shape[:2]

        pts_lidar = pointcloud2_to_xyz_array_fast(pc_msg, skip_rate=1)
        nonzero = (pts_lidar != 0).any(axis=1)
        pts_lidar = pts_lidar[nonzero]
        if pts_lidar.shape[0] == 0:
            self.pub_image.publish(img_msg)
            return

        img_pts, pts_cam_front, in_front = self.project_to_image(pts_lidar)
        if img_pts is None:
            self.pub_image.publish(img_msg)
            return
        pts_lidar_front = pts_lidar[in_front]

        # YOLO person detection
        results = self.model(frame, verbose=False, conf=CONF_THRESHOLD,
                             classes=[PERSON_CLASS_ID])[0]

        markers = MarkerArray()
        mid = 0

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            # shrink box a bit to avoid edge bleed
            bx1, by1 = x1 + BBOX_MARGIN_PX, y1 + BBOX_MARGIN_PX
            bx2, by2 = x2 - BBOX_MARGIN_PX, y2 - BBOX_MARGIN_PX

            mask = (img_pts[:, 0] >= bx1) & (img_pts[:, 0] <= bx2) & \
                   (img_pts[:, 1] >= by1) & (img_pts[:, 1] <= by2)
            n_in = int(mask.sum())

            if n_in < MIN_POINTS_IN_BOX:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, "person (no lidar pts)",
                            (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)
                continue

            depth_m, centroid = self.foreground_depth_and_centroid(
                pts_lidar_front[mask], pts_cam_front[mask]
            )

            # draw bbox + label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"person {conf:.2f}  {depth_m:.2f}m  ({n_in} pts)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            # draw projected LiDAR points inside the box
            for (u, v) in img_pts[mask]:
                cv2.circle(frame, (int(u), int(v)), 2, (0, 255, 255), -1)

            # RViz marker in LiDAR frame
            m = Marker()
            m.header.frame_id = self.lidar_frame
            m.header.stamp = img_msg.header.stamp
            m.ns = "person"
            m.id = mid; mid += 1
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = float(centroid[0])
            m.pose.position.y = float(centroid[1])
            m.pose.position.z = float(centroid[2])
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.4
            m.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.9)
            m.lifetime.sec = 1
            markers.markers.append(m)

            self.get_logger().info(
                f"person @ {depth_m:.2f}m  lidar_xyz=({centroid[0]:+.2f}, "
                f"{centroid[1]:+.2f}, {centroid[2]:+.2f})  pts={n_in}"
            )

        self.pub_markers.publish(markers)
        out = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out.header = img_msg.header
        self.pub_image.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = PersonDetector3D()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
