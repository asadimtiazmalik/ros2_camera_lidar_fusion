import rclpy
from rclpy.node import Node

import cv2
import numpy as np

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from ultralytics import YOLO
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy


class Depth3DBBoxNode(Node):
    def __init__(self):
        super().__init__('depth_3d_bbox_node')

        depth_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Intrinsics (use your calibrated values)
        self.fx = 415.212189
        self.fy = 418.308049
        self.cx = 291.270667
        self.cy = 258.746336

        self.max_depth = 60.0

        # Models
        self.model_hanging = YOLO("/home/ros/ros2_ws/src/suspended_load_det.pt")
        self.model_worker = YOLO("/home/ros/ros2_ws/src/crane_upd.pt")

    # Extract and log class names
        self.hanging_classes = self.model_hanging.names
        self.worker_classes = self.model_worker.names
        
        self.get_logger().info(f"Hanging Load Classes: {self.hanging_classes}")
        self.get_logger().info(f"Worker Classes: {self.worker_classes}")

        # Build reverse mapping for easier lookup
        self.hanging_class_map = {v: k for k, v in self.hanging_classes.items()}
        self.worker_class_map = {v: k for k, v in self.worker_classes.items()}
        
        # Target classes (adjust based on your model - MUST BE BEFORE _print_available_classes)
        self.target_hanging_classes = ["hanging object", "rope", "hanging object with rope"]  # Updated based on model
        self.target_worker_classes = ["worker", "hanging head"]  # Updated based on model
        
        # Print all available classes for reference
        self._print_available_classes()

        self.bridge = CvBridge()

        # Subscriptions
        self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.create_subscription(Image, '/depth', self.depth_callback, depth_qos)

        self.pub = self.create_publisher(Image, '/detections_3d_image', 10)

        self.latest_depth = None

        # Smoothing memory
        self.Z_prev = None
        self.rel_prev = None
        self.hanging_depth_smoothed = None
        self.worker_depth_smoothed = None

        # Danger tracking
        self.danger_counter = 0

    # -------------------------------
    # Utility Methods
    # -------------------------------
    def _print_available_classes(self):
        """Print all available classes from both models for configuration"""
        print("\n" + "="*60)
        print("AVAILABLE CLASSES FROM MODELS")
        print("="*60)
        print("\nHanging Load Model Classes:")
        print("-" * 40)
        for class_id, class_name in self.hanging_classes.items():
            print(f"  ID: {class_id:2d} | Name: {class_name}")
        
        print("\nWorker Model Classes:")
        print("-" * 40)
        for class_id, class_name in self.worker_classes.items():
            print(f"  ID: {class_id:2d} | Name: {class_name}")
        
        print("\n" + "="*60)
        print("UPDATE THESE LISTS IN __init__ TO MATCH YOUR CLASSES:")
        print("-" * 40)
        print(f"target_hanging_classes = {self.target_hanging_classes}")
        print(f"target_worker_classes = {self.target_worker_classes}")
        print("="*60 + "\n")

    # -------------------------------
    # Class Detection Helpers
    # -------------------------------
    def is_hanging_load(self, class_id):
        """Check if detected class is a hanging load (suspended load with rope/chain)"""
        class_name = self.hanging_classes.get(class_id, "unknown")
        return any(target in class_name.lower() for target in self.target_hanging_classes)
    
    def is_worker(self, class_id):
        """Check if detected class is a worker/person"""
        class_name = self.worker_classes.get(class_id, "unknown")
        return any(target in class_name.lower() for target in self.target_worker_classes)
    
    def get_class_name(self, model_type, class_id):
        """Get human-readable class name"""
        if model_type == "hanging":
            return self.hanging_classes.get(class_id, f"unknown_{class_id}")
        else:
            return self.worker_classes.get(class_id, f"unknown_{class_id}")
    
    # -------------------------------
    # 3D Box Projection (KITTI-style)
    # -------------------------------
    def pixel_to_3d(self, x, y, depth):
        """Convert pixel coordinates to 3D world coordinates using camera intrinsics"""
        X = (x - self.cx) * depth / self.fx
        Y = (y - self.cy) * depth / self.fy
        Z = depth
        return np.array([X, Y, Z])
    
    def point_3d_to_pixel(self, point_3d):
        """Project 3D point to 2D pixel coordinates"""
        if point_3d[2] <= 0:
            return None
        
        x = int(self.fx * point_3d[0] / point_3d[2] + self.cx)
        y = int(self.fy * point_3d[1] / point_3d[2] + self.cy)
        return (x, y)
    
    def estimate_3d_box_dimensions(self, bbox_2d, depth):
        """Estimate 3D bounding box dimensions from 2D bbox and depth"""
        x1, y1, x2, y2 = bbox_2d
        
        # Width and height in pixels
        width_pixels = x2 - x1
        height_pixels = y2 - y1
        
        # Estimate 3D dimensions (in meters)
        # These are rough estimates - adjust based on your object types
        width_3d = (width_pixels * depth) / self.fx * 0.5  # Object width
        height_3d = (height_pixels * depth) / self.fy * 1.5  # Object height
        length_3d = depth * 0.3  # Object length (depth)
        
        return width_3d, height_3d, length_3d
    
    def get_3d_box_corners(self, center_3d, dimensions):
        """Generate 8 corners of a 3D bounding box"""
        width, height, length = dimensions
        cx, cy, cz = center_3d
        
        # 8 corners of the box relative to center
        corners = np.array([
            [-width/2, -height/2, -length/2],
            [width/2, -height/2, -length/2],
            [width/2, height/2, -length/2],
            [-width/2, height/2, -length/2],
            [-width/2, -height/2, length/2],
            [width/2, -height/2, length/2],
            [width/2, height/2, length/2],
            [-width/2, height/2, length/2]
        ])
        
        # Translate to center position
        corners = corners + np.array([cx, cy, cz])
        return corners
    
    def draw_3d_box(self, img, bbox_2d, depth, color, label):
        """Draw KITTI-style 3D bounding box"""
        x1, y1, x2, y2 = bbox_2d
        
        # Get center of 2D box in 3D space
        cx_pixel = (x1 + x2) / 2
        cy_pixel = (y1 + y2) / 2
        center_3d = self.pixel_to_3d(cx_pixel, cy_pixel, depth)
        
        # Estimate 3D box dimensions
        dimensions = self.estimate_3d_box_dimensions(bbox_2d, depth)
        
        # Get 8 corners of 3D box
        corners_3d = self.get_3d_box_corners(center_3d, dimensions)
        
        # Project corners to 2D
        corners_2d = []
        for corner in corners_3d:
            pixel = self.point_3d_to_pixel(corner)
            if pixel is not None:
                corners_2d.append(pixel)
            else:
                corners_2d.append(None)
        
        # Draw 3D box edges (12 edges of a cube)
        edges = [
            # Bottom face
            (0, 1), (1, 2), (2, 3), (3, 0),
            # Top face
            (4, 5), (5, 6), (6, 7), (7, 4),
            # Vertical edges
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]
        
        for edge in edges:
            pt1_idx, pt2_idx = edge
            if corners_2d[pt1_idx] is not None and corners_2d[pt2_idx] is not None:
                cv2.line(img, corners_2d[pt1_idx], corners_2d[pt2_idx], color, 2)
        
        # Draw corners as circles
        for corner in corners_2d:
            if corner is not None:
                cv2.circle(img, corner, 3, color, -1)
        
        # Draw 2D bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label with depth info
        label_text = f"{label} | Z: {depth:.2f}m"
        cv2.putText(img, label_text,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2)

    # -------------------------------
    # Depth Handling
    # -------------------------------
    def depth_callback(self, msg):
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        self.latest_depth = depth.astype(np.float32)

    def get_robust_depth(self, roi):
        """Get robust depth using multiple strategies"""
        h, w = roi.shape
        roi_center = roi[h//4:3*h//4, w//4:3*w//4]

        valid = roi_center[(roi_center > 0) & (roi_center < self.max_depth)]

        if len(valid) < 30:
            return None

        # Use percentile-based approach (gets closest values)
        # 25th percentile gets the closest quarter of measurements
        percentile_25 = np.percentile(valid, 25)
        
        return float(percentile_25)

    def get_worker_depth(self, roi):
        """Optimized depth extraction for workers - prioritizes top region where head is"""
        h, w = roi.shape
        
        # Focus more on upper part of ROI (head/torso area)
        roi_upper = roi[0:int(h*0.6), int(w*0.25):int(w*0.75)]
        
        valid = roi_upper[(roi_upper > 0) & (roi_upper < self.max_depth)]

        if len(valid) < 20:
            # Fallback to center sampling
            roi_center = roi[h//4:3*h//4, w//4:3*w//4]
            valid = roi_center[(roi_center > 0) & (roi_center < self.max_depth)]
            if len(valid) < 20:
                return None

        # Use 20th percentile - gets the closest values (avoids background)
        percentile_20 = np.percentile(valid, 20)
        
        return float(percentile_20)

    def get_hanging_object_depth(self, roi):
        """Optimized depth extraction for hanging objects"""
        h, w = roi.shape
        
        # Use slightly larger sampling area for hanging objects
        roi_center = roi[h//6:5*h//6, w//6:5*w//6]
        
        valid = roi_center[(roi_center > 0) & (roi_center < self.max_depth)]

        if len(valid) < 30:
            return None

        # Use 15th percentile for hanging objects (close to minimum but more stable)
        percentile_15 = np.percentile(valid, 15)
        
        return float(percentile_15)

    def get_min_depth(self, roi):
        """Simple approach: just take minimum valid depth"""
        valid = roi[(roi > 0) & (roi < self.max_depth)]
        
        if len(valid) < 10:
            return None
        
        return float(np.min(valid))

    def smooth_depth(self, Z, which_object="generic"):
        """Smooth depth values for stable tracking"""
        alpha = 0.2  # lower = smoother

        if which_object == "hanging":
            if self.hanging_depth_smoothed is None:
                self.hanging_depth_smoothed = Z
                return Z
            Z_smooth = alpha * Z + (1 - alpha) * self.hanging_depth_smoothed
            self.hanging_depth_smoothed = Z_smooth
        elif which_object == "worker":
            if self.worker_depth_smoothed is None:
                self.worker_depth_smoothed = Z
                return Z
            Z_smooth = alpha * Z + (1 - alpha) * self.worker_depth_smoothed
            self.worker_depth_smoothed = Z_smooth
        else:
            # Fallback for generic smoothing
            if self.Z_prev is None:
                self.Z_prev = Z
                return Z
            Z_smooth = alpha * Z + (1 - alpha) * self.Z_prev
            self.Z_prev = Z_smooth
            return Z_smooth

        return Z_smooth

    # -------------------------------
    # Main Callback
    # -------------------------------
    def image_callback(self, msg):

        if self.latest_depth is None:
            return

        image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        depth = self.latest_depth

        res_hanging = self.model_hanging(image)[0]
        res_worker = self.model_worker(image)[0]

        hanging_depth = None
        hanging_class_name = None
        worker_depth = None
        worker_class_name = None

        # Debug: Log all detected classes
        if len(res_hanging.boxes) > 0:
            hanging_detected = [(int(box.cls[0]), self.get_class_name("hanging", int(box.cls[0]))) for box in res_hanging.boxes]
            self.get_logger().debug(f"Hanging detections: {hanging_detected}")
        
        if len(res_worker.boxes) > 0:
            worker_detected = [(int(box.cls[0]), self.get_class_name("worker", int(box.cls[0]))) for box in res_worker.boxes]
            self.get_logger().debug(f"Worker detections: {worker_detected}")

        # ---------------- Hanging Object (with rope/chain) ----------------
        for box in res_hanging.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = self.get_class_name("hanging", cls)

            # Check confidence and class type
            if conf < 0.5:
                continue
            
            if not self.is_hanging_load(cls):
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            Z = self.compute_depth(depth, x1, y1, x2, y2, object_type="hanging")

            if Z is not None:
                hanging_depth = Z  # Already smoothed in compute_depth
                hanging_class_name = class_name
                # Draw KITTI-style 3D box
                self.draw_3d_box(image, (x1, y1, x2, y2), hanging_depth, (0, 255, 0), f"Hanging ({class_name})")

        # ---------------- Worker / Person ----------------
        for box in res_worker.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = self.get_class_name("worker", cls)

            # Check confidence and class type
            if conf < 0.5:
                continue
            
            if not self.is_worker(cls):
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

            Z = self.compute_depth(depth, x1, y1, x2, y2, object_type="worker")

            if Z is not None:
                worker_depth = Z  # Already smoothed in compute_depth
                worker_class_name = class_name
                # Draw KITTI-style 3D box
                self.draw_3d_box(image, (x1, y1, x2, y2), worker_depth, (0, 0, 255), f"Worker ({class_name})")

        # ---------------- Relative Depth (Accurate Distance) ----------------
        if hanging_depth is not None and worker_depth is not None:

            relative_distance = abs(hanging_depth - worker_depth)

            if self.rel_prev is None:
                self.rel_prev = relative_distance

            relative_distance = 0.2 * relative_distance + 0.8 * self.rel_prev
            self.rel_prev = relative_distance

            # Display accurate distance info
            info_text = f"Distance: {relative_distance:.2f}m | Hanging: {hanging_depth:.2f}m ({hanging_class_name}) | Worker: {worker_depth:.2f}m ({worker_class_name})"
            cv2.putText(image, info_text,
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

            if relative_distance < 5.0:
                self.danger_counter += 1
            else:
                self.danger_counter = 0

            if self.danger_counter > 5:
                cv2.putText(image, "🚨 DANGER 🚨",
                            (50, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            2.0, (0, 0, 255), 5)

        out = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        self.pub.publish(out)

    # -------------------------------
    # Depth computation
    # -------------------------------
    def compute_depth(self, depth, x1, y1, x2, y2, object_type="generic"):
        """Compute depth using object-specific optimization"""
        h, w = depth.shape

        x1, x2 = np.clip([x1, x2], 0, w-1)
        y1, y2 = np.clip([y1, y2], 0, h-1)

        if x2 <= x1 or y2 <= y1:
            return None

        roi = depth[y1:y2, x1:x2]

        # Use appropriate depth extraction method based on object type
        if object_type == "worker":
            Z = self.get_worker_depth(roi)
        elif object_type == "hanging":
            Z = self.get_hanging_object_depth(roi)
        else:
            Z = self.get_robust_depth(roi)

        if Z is None:
            return None

        return self.smooth_depth(Z, object_type)

    # Drawing removed - using draw_3d_box instead


def main(args=None):
    rclpy.init(args=args)
    node = Depth3DBBoxNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()