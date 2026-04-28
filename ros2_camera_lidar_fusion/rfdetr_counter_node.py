#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
import cv2
import torch

import supervision as sv
from rfdetr import RFDETRMedium
from trackers import ByteTrackTracker


class PeopleCounterNode(Node):

    def __init__(self):
        super().__init__("rf_detr_people_counter")

        # -------------------------------
        # ROS IO
        # -------------------------------
        self.sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self.image_callback,
            10
        )

        self.pub = self.create_publisher(
            Image,
            "/camera/annotated",
            10
        )

        self.bridge = CvBridge()

        # -------------------------------
        # DEVICE
        # -------------------------------
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.get_logger().info(f"Using device: {self.device}")

        # -------------------------------
        # MODEL + TRACKER
        # -------------------------------
        self.model = RFDETRMedium(device=self.device)
        self.model.optimize_for_inference()
        self.tracker = ByteTrackTracker()

        # -------------------------------
        # ANNOTATORS
        # -------------------------------
        self.box_annotator = sv.BoxAnnotator(color=sv.Color(0,255,0), thickness=2)
        self.label_annotator = sv.LabelAnnotator()

        # -------------------------------
        # ZONE CONFIG
        # -------------------------------
        self.ORIG_W, self.ORIG_H = 1875, 980
        self.ZONE_ORIG = np.array([
            [349, 5],
            [1253, 978],
            [1823, 974],
            [1818, 10]
        ], dtype=np.int32)

        # -------------------------------
        # MEMORY + COUNTS
        # -------------------------------
        self.tracks_memory = {}
        self.count_up = 0
        self.count_down = 0

        self.get_logger().info("RF-DETR People Counter Node Started")

    # =====================================================
    # UTILS
    # =====================================================
    def get_center(self, box):
        x1, y1, x2, y2 = box
        return np.array([(x1+x2)/2, (y1+y2)/2])

    # =====================================================
    # CALLBACK
    # =====================================================
    def image_callback(self, msg):

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        H, W = frame.shape[:2]

        # -------------------------------
        # SCALE ZONE
        # -------------------------------
        scale_x = W / self.ORIG_W
        scale_y = H / self.ORIG_H
        ZONE = (self.ZONE_ORIG * np.array([scale_x, scale_y])).astype(np.int32)

        def in_zone(point):
            return cv2.pointPolygonTest(
                ZONE,
                (float(point[0]), float(point[1])),
                False
            ) >= 0

        # -------------------------------
        # DETECTION
        # -------------------------------
        result = self.model.predict(frame, threshold=0.5)

        # keep persons only
        detections = result[result.class_id == 1]

        frame = self.box_annotator.annotate(frame, detections)
        frame = self.label_annotator.annotate(frame, detections)

        # -------------------------------
        # TRACKING
        # -------------------------------
        tracked = self.tracker.update(detections)

        # -------------------------------
        # COUNTING
        # -------------------------------
        for t in tracked:

            box = t[0]
            tid = int(t[3])
            center = self.get_center(box)

            if tid not in self.tracks_memory:
                self.tracks_memory[tid] = {
                    "positions": [],
                    "inside": None,
                    "inside_streak": 0,
                    "outside_streak": 0
                }

            mem = self.tracks_memory[tid]
            mem["positions"].append(center)

            if len(mem["positions"]) > 20:
                mem["positions"].pop(0)

            inside_now = in_zone(center)

            # streak update
            if inside_now:
                mem["inside_streak"] += 1
                mem["outside_streak"] = 0
            else:
                mem["outside_streak"] += 1
                mem["inside_streak"] = 0

            STREAK_THRESH = 1
            if mem["inside"] is None:
                if mem["inside_streak"] >= STREAK_THRESH:
                    mem["inside"] = True
                elif mem["outside_streak"] >= STREAK_THRESH:
                    mem["inside"] = False

            else:
                if not mem["inside"] and mem["inside_streak"] >= STREAK_THRESH:
                    self.count_up += 1
                    mem["inside"] = True

                elif mem["inside"] and mem["outside_streak"] >= STREAK_THRESH:
                    self.count_down += 1
                    mem["inside"] = False

        # -------------------------------
        # TRAJECTORIES
        # -------------------------------
        for idx, (tid, mem) in enumerate(self.tracks_memory.items()):

            positions = mem["positions"]

            color = (
                (37 * idx) % 255,
                (17 * idx) % 255,
                (97 * idx) % 255
            )

            for j in range(1, len(positions)):
                pt1 = tuple(positions[j-1].astype(int))
                pt2 = tuple(positions[j].astype(int))
                cv2.line(frame, pt1, pt2, color, 2)

        # -------------------------------
        # DRAW ZONE + TEXT
        # -------------------------------
        cv2.polylines(frame, [ZONE], True, (0,0,255), 2)

        cv2.putText(frame, f"Enter: {self.count_up}",
                    (30,50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,255,0), 3)

        cv2.putText(frame, f"Exit: {self.count_down}",
                    (30,100), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,0,255), 3)

        # -------------------------------
        # PUBLISH IMAGE
        # -------------------------------
        out_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        self.pub.publish(out_msg)


# =========================================================
# MAIN
# =========================================================
def main(args=None):
    rclpy.init(args=args)
    node = PeopleCounterNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
