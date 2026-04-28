#!/usr/bin/env python3
"""
Detects persons (COCO YOLO) and hanging-loads (custom YOLO) in the camera
image, fits a KITTI-style oriented 3D bounding box to each using LiDAR, and
reports each object's distance plus the pairwise distance between every
person and every hanging-load.

Subscribes:
    /image_raw        sensor_msgs/Image
    /lidar_points     sensor_msgs/PointCloud2

Publishes:
    /hazard/image     sensor_msgs/Image              annotated frame
    /hazard/markers   visualization_msgs/MarkerArray 3D boxes + distance lines
"""

import os
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import cv2
import open3d as o3d
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer
from ultralytics import YOLO

from ros2_camera_lidar_fusion.read_yaml import extract_configuration
from ros2_camera_lidar_fusion.lidar_camera_projection import (
    load_extrinsic_matrix, load_camera_calibration, pointcloud2_to_xyz_array_fast
)


# ── configuration ────────────────────────────────────────────────────────────
PERSON_MODEL          = "yolov8n.pt"
PERSON_CLASS_IDS      = [0]                               # COCO person
HANGING_MODEL         = "/ros2_ws/src/suspended_load_v2.pt"
HANGING_CLASS_IDS     = [0, 2]                            # Hanging Object / with rope
CRANE_MODEL           = "/ros2_ws/src/crane_upd.pt"   # detects crane

CONF_THRESHOLD        = 0.4
BBOX_MARGIN_PX        = 3
FG_PERCENTILE         = 0.30     # use nearest 30 % of box depths as foreground
MAD_TOLERANCE         = 2.5      # reject points further than N*MAD from fg median
MIN_POINTS_FOR_BOX    = 8        # need at least this many fg pts to fit an OBB
DANGER_DISTANCE_M     = 3.0      # worker-load distance below this is "danger"

# Frustum-expansion association (Premebida '14 / Frustum-PointNets '18 style).
# When no LiDAR points fall inside the 2-D bbox — most likely due to extrinsic
# drift — we grow the search window and run DBSCAN in 3-D to pick the coherent
# cluster whose 2-D projection best matches the detection.
MAX_EXPANSION_PX = {
    "hanging": 120,
    "crane":    80,
    "person":   25,
    "other":    40,
}
DBSCAN_EPS         = 0.6   # metres
DBSCAN_MIN_POINTS  = 5
CLUSTER_DEPTH_BIAS = 3.0   # weight on depth in cluster score (prefer foreground)

# Fallback thresholds
IOU_FALLBACK_THRESHOLD = 0.3    # min IoU between bboxes for inheritance
TEMPORAL_CACHE_SEC     = 2.0    # keep last-known-good 3-D estimate for this long

# per-class BGR colours
COLOURS = {
    "person":          (0, 255,   0),
    "Hanging Object":  (0, 200, 255),
    "Hanging Object with rope": (0, 100, 255),
    "crane":           (255, 100,   0),
}


def categorize(label: str) -> str:
    """Map a raw class label to a coarse category used for pairing."""
    n = label.lower()
    if "person" in n or "worker" in n:
        return "person"
    if "crane" in n:
        return "crane"
    if "hang" in n or "load" in n:
        return "hanging"
    return "other"

# edges of a 3-D box corner graph  (used for wireframe drawing)
BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),    # bottom
    (4, 5), (5, 6), (6, 7), (7, 4),    # top
    (0, 4), (1, 5), (2, 6), (3, 7),    # vertical
]


@dataclass
class Detection:
    label: str
    conf:  float
    bbox:  tuple                         # (x1,y1,x2,y2)
    category: str = "other"              # person / hanging / crane / other
    depth_m: float = 0.0
    centroid_lidar: np.ndarray = None    # (3,)
    corners_lidar:  np.ndarray = None    # (8, 3) — KITTI-style corners
    colour: tuple = (255, 255, 255)
    search_margin: int = 0               # px of bbox expansion used for assoc.
    source: str = "none"                 # lidar / lidar_expanded / cross_class / temporal


class SuspendedLoadMonitor(Node):
    def __init__(self):
        super().__init__("suspended_load_monitor_node")

        cfg = extract_configuration()
        cfg_dir = cfg['general']['config_folder']
        self.T_lidar_to_cam = load_extrinsic_matrix(
            os.path.join(cfg_dir, cfg['general']['camera_extrinsic_calibration'])
        )
        self.camera_matrix, self.dist_coeffs = load_camera_calibration(
            os.path.join(cfg_dir, cfg['general']['camera_intrinsic_calibration'])
        )
        self.lidar_frame = cfg['lidar'].get('frame_id', 'hesai_lidar')

        self.person_model  = YOLO(PERSON_MODEL)
        self.hanging_model = YOLO(HANGING_MODEL)
        self.crane_model   = YOLO(CRANE_MODEL)
        self.get_logger().info(f"hanging model classes: {self.hanging_model.names}")
        self.get_logger().info(f"crane   model classes: {self.crane_model.names}")

        # IDs in crane_upd.pt whose label contains "crane" (other classes ignored
        # to avoid duplicate worker/hanging detections from this model)
        self.crane_class_ids = [
            cid for cid, name in self.crane_model.names.items()
            if "crane" in name.lower()
        ]
        self.get_logger().info(f"crane class IDs used: {self.crane_class_ids}")

        self.bridge = CvBridge()
        self.img_sub = Subscriber(self, Image, cfg['camera']['image_topic'])
        self.pc_sub  = Subscriber(self, PointCloud2, cfg['lidar']['lidar_topic'])
        self.ts = ApproximateTimeSynchronizer(
            [self.img_sub, self.pc_sub], queue_size=10, slop=0.1
        )
        self.ts.registerCallback(self.sync_callback)

        self.pub_image   = self.create_publisher(Image, "/hazard/image", 1)
        self.pub_markers = self.create_publisher(MarkerArray, "/hazard/markers", 1)

        # temporal cache of last-good 3-D estimates per category
        # { category: [ {bbox, depth_m, centroid_lidar, corners_lidar, stamp}, ... ] }
        self.last_known = defaultdict(list)

        self.get_logger().info("SuspendedLoadMonitor ready.")

    # ── geometry helpers ──────────────────────────────────────────────────
    def lidar_to_cam(self, pts):
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        h = np.hstack((pts.astype(np.float64), ones))
        return (self.T_lidar_to_cam @ h.T).T[:, :3]

    def project_cam_to_image(self, pts_cam):
        rvec = np.zeros((3, 1)); tvec = np.zeros((3, 1))
        img_pts, _ = cv2.projectPoints(
            pts_cam.astype(np.float64), rvec, tvec,
            self.camera_matrix, self.dist_coeffs
        )
        return img_pts.reshape(-1, 2)

    def project_lidar_to_image(self, pts_lidar):
        pts_cam_all = self.lidar_to_cam(pts_lidar)
        front = (pts_cam_all[:, 2] > 0.3) & (pts_cam_all[:, 2] < 30.0)
        if not np.any(front):
            return None, None, front
        img_pts = self.project_cam_to_image(pts_cam_all[front])
        return img_pts, pts_cam_all[front], front

    @staticmethod
    def fit_oriented_box(pts_lidar):
        if pts_lidar.shape[0] < MIN_POINTS_FOR_BOX:
            return None, None
        try:
            pc = o3d.geometry.PointCloud()
            pc.points = o3d.utility.Vector3dVector(pts_lidar.astype(np.float64))
            obb = pc.get_oriented_bounding_box()
            corners = np.asarray(obb.get_box_points())
            centre = corners.mean(axis=0)
            local = corners - centre
            order = np.argsort(local[:, 2])
            bottom = corners[order[:4]]
            top    = corners[order[4:]]
            def ring_sort(pts4):
                c = pts4.mean(axis=0)
                angles = np.arctan2(pts4[:, 1] - c[1], pts4[:, 0] - c[0])
                return pts4[np.argsort(angles)]
            corners = np.vstack([ring_sort(bottom), ring_sort(top)])
            return np.asarray(obb.get_center()), corners
        except Exception:
            return None, None

    def draw_3d_box(self, img, corners_lidar, colour, thickness=2):
        pts_cam = self.lidar_to_cam(corners_lidar)
        if np.any(pts_cam[:, 2] < 0.1):
            return
        img_pts = self.project_cam_to_image(pts_cam).astype(int)
        for i, j in BOX_EDGES:
            cv2.line(img, tuple(img_pts[i]), tuple(img_pts[j]),
                     colour, thickness, cv2.LINE_AA)
        nearest = np.argsort(pts_cam[:, 2])[:4]
        if len(nearest) == 4:
            a, b, c, d = nearest
            cv2.line(img, tuple(img_pts[a]), tuple(img_pts[c]), colour, 1, cv2.LINE_AA)
            cv2.line(img, tuple(img_pts[b]), tuple(img_pts[d]), colour, 1, cv2.LINE_AA)

    # ── frustum-expansion association ────────────────────────────────────
    def _associate_points(self, det, img_pts, pts_cam, pts_lidar):
        x1, y1, x2, y2 = det.bbox
        bbox_cx = 0.5 * (x1 + x2)
        bbox_cy = 0.5 * (y1 + y2)

        max_margin = MAX_EXPANSION_PX.get(det.category, 40)
        margins = [-BBOX_MARGIN_PX]
        for m in (10, 25, 50, 80, max_margin):
            if m > max_margin:
                continue
            if m != margins[-1]:
                margins.append(m)

        for margin in margins:
            bx1, by1 = x1 - margin, y1 - margin
            bx2, by2 = x2 + margin, y2 + margin
            mask = ((img_pts[:, 0] >= bx1) & (img_pts[:, 0] <= bx2) &
                    (img_pts[:, 1] >= by1) & (img_pts[:, 1] <= by2))
            n_in = int(mask.sum())
            if n_in < MIN_POINTS_FOR_BOX:
                continue

            pts_lidar_sub = pts_lidar[mask]
            pts_cam_sub   = pts_cam[mask]
            img_pts_sub   = img_pts[mask]

            if margin <= 0:
                return pts_lidar_sub, pts_cam_sub, 0

            try:
                pc = o3d.geometry.PointCloud()
                pc.points = o3d.utility.Vector3dVector(pts_lidar_sub.astype(np.float64))
                labels = np.array(pc.cluster_dbscan(
                    eps=DBSCAN_EPS, min_points=DBSCAN_MIN_POINTS,
                    print_progress=False
                ))
            except Exception:
                continue
            if labels.size == 0 or labels.max() < 0:
                continue

            best_lbl = -1
            best_score = np.inf
            bbox_centre = np.array([bbox_cx, bbox_cy])
            for lbl in range(labels.max() + 1):
                cm = labels == lbl
                if cm.sum() < MIN_POINTS_FOR_BOX:
                    continue
                pix_c  = img_pts_sub[cm].mean(axis=0)
                pix_d  = float(np.linalg.norm(pix_c - bbox_centre))
                depth  = float(pts_cam_sub[cm, 2].mean())
                score  = pix_d + CLUSTER_DEPTH_BIAS * depth
                if score < best_score:
                    best_score = score
                    best_lbl = lbl

            if best_lbl >= 0:
                cm = labels == best_lbl
                return pts_lidar_sub[cm], pts_cam_sub[cm], margin

        return None

    def process_detection(self, det, img_pts, pts_cam_front, pts_lidar_front):
        result = self._associate_points(det, img_pts, pts_cam_front, pts_lidar_front)
        if result is None:
            return False
        pts_lidar_box, pts_cam_box, margin_used = result
        det.search_margin = margin_used

        depths = pts_cam_box[:, 2]
        # foreground: nearest percentile, then MAD-based outlier rejection
        fg_thresh = np.quantile(depths, FG_PERCENTILE)
        fg = depths <= fg_thresh
        fg_depths = depths[fg]
        fg_pts    = pts_lidar_box[fg]
        med = np.median(fg_depths)
        mad = np.median(np.abs(fg_depths - med)) + 1e-6
        keep = np.abs(fg_depths - med) <= MAD_TOLERANCE * mad
        fg_pts    = fg_pts[keep]
        fg_depths = fg_depths[keep]
        if fg_pts.shape[0] < MIN_POINTS_FOR_BOX:
            return False

        det.depth_m = float(np.median(fg_depths))

        centre, corners = self.fit_oriented_box(fg_pts)
        if centre is None:
            return False
        det.centroid_lidar = centre
        det.corners_lidar  = corners
        det.source = "lidar_expanded" if margin_used > 0 else "lidar"
        return True

    # ── IoU + fallback helpers ───────────────────────────────────────────
    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return float(inter) / float(ua) if ua > 0 else 0.0

    def _inherit_from(self, dst, src, source_tag):
        dst.depth_m        = src.depth_m
        dst.centroid_lidar = src.centroid_lidar
        dst.corners_lidar  = src.corners_lidar
        dst.source         = source_tag
        dst.search_margin  = src.search_margin

    def _cross_class_fallback(self, failed, valid):
        """For failed hanging detections, inherit from a valid hanging
        detection of the sibling class that overlaps enough."""
        recovered = []
        for d in failed:
            if d.category != "hanging":
                continue
            # candidate donors: valid hanging detections with a *different* label
            donors = [v for v in valid
                      if v.category == "hanging" and v.label != d.label]
            best = None
            best_iou = IOU_FALLBACK_THRESHOLD
            for v in donors:
                i = self._iou(d.bbox, v.bbox)
                if i > best_iou:
                    best_iou, best = i, v
            if best is not None:
                self._inherit_from(d, best, "cross_class")
                recovered.append(d)
                self.get_logger().info(
                    f"[cross-class] {d.label} inherited from {best.label} "
                    f"(IoU={best_iou:.2f}, depth={d.depth_m:.2f}m)"
                )
        return recovered

    def _temporal_fallback(self, failed, now_sec):
        """For still-failed detections, try last-known-good per-category cache."""
        recovered = []
        for d in failed:
            cache_list = self.last_known.get(d.category, [])
            if not cache_list:
                continue
            best = None
            best_iou = IOU_FALLBACK_THRESHOLD
            for entry in cache_list:
                if now_sec - entry["stamp"] > TEMPORAL_CACHE_SEC:
                    continue
                i = self._iou(d.bbox, entry["bbox"])
                if i > best_iou:
                    best_iou, best = i, entry
            if best is not None:
                d.depth_m        = best["depth_m"]
                d.centroid_lidar = best["centroid_lidar"]
                d.corners_lidar  = best["corners_lidar"]
                d.source         = "temporal"
                d.search_margin  = 0
                recovered.append(d)
                self.get_logger().info(
                    f"[temporal] {d.label} inherited from cache "
                    f"(IoU={best_iou:.2f}, age={now_sec - best['stamp']:.2f}s, "
                    f"depth={d.depth_m:.2f}m)"
                )
        return recovered

    def _update_cache(self, valid, now_sec):
        """Store real (lidar / lidar_expanded) hits; purge stale entries."""
        for d in valid:
            if d.source not in ("lidar", "lidar_expanded"):
                continue
            self.last_known[d.category].append({
                "bbox":           d.bbox,
                "depth_m":        d.depth_m,
                "centroid_lidar": d.centroid_lidar,
                "corners_lidar":  d.corners_lidar,
                "stamp":          now_sec,
            })
        # purge stale
        for cat in list(self.last_known.keys()):
            self.last_known[cat] = [
                e for e in self.last_known[cat]
                if now_sec - e["stamp"] <= TEMPORAL_CACHE_SEC
            ]

    # ── main callback ────────────────────────────────────────────────────
    def sync_callback(self, img_msg, pc_msg):
        if img_msg.width == 0 or img_msg.height == 0 or len(img_msg.data) == 0:
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f"cv_bridge failed: {e}")
            return

        pts_lidar = pointcloud2_to_xyz_array_fast(pc_msg, skip_rate=1)
        pts_lidar = pts_lidar[(pts_lidar != 0).any(axis=1)]
        if pts_lidar.shape[0] == 0:
            self.pub_image.publish(img_msg)
            return

        img_pts, pts_cam_front, front_mask = self.project_lidar_to_image(pts_lidar)
        if img_pts is None:
            self.pub_image.publish(img_msg)
            return
        pts_lidar_front = pts_lidar[front_mask]

        # ── run all three YOLO models ─────────────────────────────────────
        detections = []

        person_results = self.person_model(
            frame, verbose=False, conf=CONF_THRESHOLD, classes=PERSON_CLASS_IDS
        )[0]
        for b in person_results.boxes:
            detections.append(Detection(
                label="person", conf=float(b.conf[0]),
                bbox=tuple(map(int, b.xyxy[0])),
                category="person",
                colour=COLOURS["person"],
            ))

        hanging_results = self.hanging_model(
            frame, verbose=False, conf=CONF_THRESHOLD, classes=HANGING_CLASS_IDS
        )[0]
        for b in hanging_results.boxes:
            cls = int(b.cls[0])
            name = self.hanging_model.names.get(cls, f"class_{cls}")
            detections.append(Detection(
                label=name, conf=float(b.conf[0]),
                bbox=tuple(map(int, b.xyxy[0])),
                category=categorize(name),
                colour=COLOURS.get(name, (255, 255, 255)),
            ))

        if self.crane_class_ids:
            crane_results = self.crane_model(
                frame, verbose=False, conf=CONF_THRESHOLD,
                classes=self.crane_class_ids
            )[0]
            for b in crane_results.boxes:
                cls = int(b.cls[0])
                name = self.crane_model.names.get(cls, f"class_{cls}")
                detections.append(Detection(
                    label=name, conf=float(b.conf[0]),
                    bbox=tuple(map(int, b.xyxy[0])),
                    category="crane",
                    colour=COLOURS.get("crane", (255, 255, 255)),
                ))

        # ── fit 3D boxes using LiDAR ──────────────────────────────────────
        valid = [d for d in detections
                 if self.process_detection(d, img_pts, pts_cam_front, pts_lidar_front)]

        # ── fallback layers for detections the LiDAR pass missed ──────────
        now_sec = img_msg.header.stamp.sec + img_msg.header.stamp.nanosec * 1e-9
        failed = [d for d in detections if d not in valid]
        if failed:
            recovered = self._cross_class_fallback(failed, valid)
            valid.extend(recovered)
            failed = [d for d in failed if d not in recovered]
        if failed:
            recovered = self._temporal_fallback(failed, now_sec)
            valid.extend(recovered)

        # update the last-known-good cache from real LiDAR hits
        self._update_cache(valid, now_sec)

        # ── draw 2D bbox + 3D wireframe + label ───────────────────────────
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), d.colour, 1)
            if d in valid:
                self.draw_3d_box(frame, d.corners_lidar, d.colour, thickness=2)
                tag = ""
                if d.source == "lidar_expanded" and d.search_margin > 0:
                    ex1, ey1 = x1 - d.search_margin, y1 - d.search_margin
                    ex2, ey2 = x2 + d.search_margin, y2 + d.search_margin
                    self._draw_dashed_rect(frame, ex1, ey1, ex2, ey2, d.colour)
                    tag = f"  [+{d.search_margin}px]"
                elif d.source == "cross_class":
                    tag = "  [cross-cls]"
                elif d.source == "temporal":
                    tag = "  [cached]"
                label = f"{d.label} {d.conf:.2f}  {d.depth_m:.2f}m{tag}"
            else:
                label = f"{d.label} {d.conf:.2f}  (no lidar)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), d.colour, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # ── pairwise distances (person↔hanging, person↔crane, hanging↔crane) ─
        persons = [d for d in valid if d.category == "person"]
        loads   = [d for d in valid if d.category == "hanging"]
        cranes  = [d for d in valid if d.category == "crane"]

        markers = MarkerArray()
        mid = 0

        # box markers for RViz
        for d in valid:
            markers.markers.append(self._box_marker(d, mid, img_msg.header.stamp))
            mid += 1

        pair_sets = [
            (persons, loads,  True,  "person-hanging"),   # danger-checked
            (persons, cranes, True,  "person-crane"),     # danger-checked
            (loads,   cranes, False, "hanging-crane"),    # informational only
        ]

        # per-detection distance labels  { id(det) : [(text, colour), ...] }
        per_det_labels = defaultdict(list)
        any_danger = False

        for group_a, group_b, check_danger, label in pair_sets:
            for a in group_a:
                for b in group_b:
                    dist = float(np.linalg.norm(a.centroid_lidar - b.centroid_lidar))
                    danger = check_danger and dist < DANGER_DISTANCE_M
                    any_danger = any_danger or danger
                    colour = ((0, 0, 255) if danger
                              else ((0, 255, 255) if check_danger else (255, 255, 0)))

                    # connecting line between the two 2-D boxes (no midpoint text)
                    ax = (a.bbox[0] + a.bbox[2]) // 2; ay = a.bbox[3]
                    bx = (b.bbox[0] + b.bbox[2]) // 2; by = b.bbox[3]
                    cv2.line(frame, (ax, ay), (bx, by), colour, 2, cv2.LINE_AA)

                    # store labels to render inside each box later
                    per_det_labels[id(a)].append((f"->{b.category} {dist:.2f}m", colour))
                    per_det_labels[id(b)].append((f"->{a.category} {dist:.2f}m", colour))

                    # RViz line marker
                    lm = Marker()
                    lm.header.frame_id = self.lidar_frame
                    lm.header.stamp = img_msg.header.stamp
                    lm.ns = label
                    lm.id = mid; mid += 1
                    lm.type = Marker.LINE_STRIP
                    lm.scale.x = 0.05
                    lm.color = ColorRGBA(
                        r=float(colour[2]) / 255.0,
                        g=float(colour[1]) / 255.0,
                        b=float(colour[0]) / 255.0,
                        a=0.9,
                    )
                    lm.points = [
                        Point(x=float(a.centroid_lidar[0]),
                              y=float(a.centroid_lidar[1]),
                              z=float(a.centroid_lidar[2])),
                        Point(x=float(b.centroid_lidar[0]),
                              y=float(b.centroid_lidar[1]),
                              z=float(b.centroid_lidar[2])),
                    ]
                    lm.lifetime.sec = 1
                    markers.markers.append(lm)

                    self.get_logger().info(
                        f"[{label}] {a.label}({a.depth_m:.2f}m) <-> "
                        f"{b.label}({b.depth_m:.2f}m): {dist:.2f} m"
                        f"{'  DANGER' if danger else ''}"
                    )

        # draw accumulated distance labels inside each detection's bbox
        self._draw_labels_in_boxes(frame, valid, per_det_labels)

        if any_danger:
            h, _ = frame.shape[:2]
            cv2.putText(frame, "DANGER: worker near suspended load / crane",
                        (20, int(h * 0.1)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 0, 255), 2, cv2.LINE_AA)

        self.pub_markers.publish(markers)
        out = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out.header = img_msg.header
        self.pub_image.publish(out)

    # ── dashed rectangle (used to show the expanded search region) ───────
    @staticmethod
    def _draw_dashed_rect(frame, x1, y1, x2, y2, colour, dash=6, gap=4):
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        def _dash_line(p1, p2):
            x1_, y1_ = p1; x2_, y2_ = p2
            length = int(np.hypot(x2_ - x1_, y2_ - y1_))
            if length <= 0:
                return
            dx = (x2_ - x1_) / length
            dy = (y2_ - y1_) / length
            t = 0
            while t < length:
                s = min(t + dash, length)
                cv2.line(frame,
                         (int(x1_ + dx * t), int(y1_ + dy * t)),
                         (int(x1_ + dx * s), int(y1_ + dy * s)),
                         colour, 1, cv2.LINE_AA)
                t += dash + gap
        _dash_line((x1, y1), (x2, y1))
        _dash_line((x2, y1), (x2, y2))
        _dash_line((x2, y2), (x1, y2))
        _dash_line((x1, y2), (x1, y1))

    # ── draw per-detection distance labels inside their 2-D boxes ────────
    @staticmethod
    def _draw_labels_in_boxes(frame, detections, per_det_labels):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.42
        thick = 1
        line_h = 14
        img_h, img_w = frame.shape[:2]

        for d in detections:
            labels = per_det_labels.get(id(d), [])
            if not labels:
                continue
            x1, y1, x2, y2 = d.bbox
            # start just below the top edge of the box, inside the box
            tx = max(x1 + 3, 0)
            ty = max(y1 + 14, 14)
            for txt, col in labels:
                # stop once we overflow the bottom of the box (or image)
                if ty > min(y2 - 2, img_h - 2):
                    break
                (tw, th), _ = cv2.getTextSize(txt, font, scale, thick)
                # also clamp horizontally so text doesn't spill past box / image
                bx2 = min(tx + tw + 4, x2 - 1, img_w - 1)
                cv2.rectangle(frame, (tx - 2, ty - th - 2),
                              (bx2, ty + 2), (0, 0, 0), -1)
                cv2.putText(frame, txt, (tx, ty), font, scale, col, thick, cv2.LINE_AA)
                ty += line_h

    # ── RViz marker for a 3D box ─────────────────────────────────────────
    def _box_marker(self, d, mid, stamp):
        m = Marker()
        m.header.frame_id = self.lidar_frame
        m.header.stamp = stamp
        m.ns = "box"
        m.id = mid
        m.type = Marker.LINE_LIST
        m.scale.x = 0.03
        b, g, r = d.colour
        m.color = ColorRGBA(r=r/255.0, g=g/255.0, b=b/255.0, a=0.9)
        for i, j in BOX_EDGES:
            ci = d.corners_lidar[i]; cj = d.corners_lidar[j]
            m.points.append(Point(x=float(ci[0]), y=float(ci[1]), z=float(ci[2])))
            m.points.append(Point(x=float(cj[0]), y=float(cj[1]), z=float(cj[2])))
        m.lifetime.sec = 1
        return m


def main(args=None):
    rclpy.init(args=args)
    node = SuspendedLoadMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
