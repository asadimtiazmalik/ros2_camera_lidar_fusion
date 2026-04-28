#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO

class DiagonalPeopleCounter(Node):
    def __init__(self):
        super().__init__('diagonal_people_counter')

        # Line endpoints (adjust for your camera view)
        self.LINE = ((100, 100), (500, 400))  # (x1, y1), (x2, y2)

        self.enter_count = 0
        self.exit_count = 0
        self.previous_centroids = []

        self.bridge = CvBridge()

        # Load YOLOv8 model
        self.model = YOLO('yolov8n.pt')
        print("[INFO] YOLOv8 model loaded")

        # Subscriber and Publisher
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )
        self.pub_frame = self.create_publisher(
            Image,
            '/people_counter/output_image',
            10
        )

        print("[INFO] DiagonalPeopleCounter node started.")

        # Frame counter for debug
        self.frame_count = 0

    def calculate_centroid(self, box):
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return (cx, cy)

    def side_of_line(self, point):
        (x1, y1), (x2, y2) = self.LINE
        x, y = point
        return (x - x1)*(y2 - y1) - (y - y1)*(x2 - x1)

    def image_callback(self, msg):
        self.frame_count += 1
        # Convert ROS Image to OpenCV
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # DEBUG: check frame
        if frame is not None:
            print(f"[DEBUG] Frame #{self.frame_count} received: shape={frame.shape}, dtype={frame.dtype}")
        else:
            print(f"[ERROR] Frame #{self.frame_count} is None!")
            return

        # YOLOv8 detection
        results = self.model(frame)
        current_centroids = []

        for r in results:
            for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                if int(cls) == 0:  # person class
                    x1, y1, x2, y2 = map(int, box)
                    centroid = self.calculate_centroid((x1, y1, x2, y2))
                    current_centroids.append(centroid)

                    # Draw box and centroid
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(frame, centroid, 5, (0, 0, 255), -1)

                    print(f"[DEBUG] Detected person: bbox=({x1},{y1},{x2},{y2}), centroid={centroid}, confidence={conf:.2f}")

        # Count crossings
        for c in current_centroids:
            for pc in self.previous_centroids:
                if self.side_of_line(pc) * self.side_of_line(c) < 0:
                    if c[1] > pc[1]:
                        self.enter_count += 1
                        print(f"[CROSS] Person entered: from {pc} to {c}")
                    else:
                        self.exit_count += 1
                        print(f"[CROSS] Person exited: from {pc} to {c}")

        self.previous_centroids = current_centroids

        # Draw line and counters
        cv2.line(frame, self.LINE[0], self.LINE[1], (255, 0, 0), 2)
        cv2.putText(frame, f'Enter: {self.enter_count}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(frame, f'Exit: {self.exit_count}', (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Publish annotated frame
        self.pub_frame.publish(self.bridge.cv2_to_imgmsg(frame, encoding='bgr8'))

def main(args=None):
    rclpy.init(args=args)
    node = DiagonalPeopleCounter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
