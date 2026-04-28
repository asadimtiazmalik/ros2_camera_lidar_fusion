#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO

class WorkerDetector(Node):
    def __init__(self):
        super().__init__('worker_detector')
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10)
        self.bridge = CvBridge()

        # Load YOLO model
        self.model = YOLO('crane_upd.pt')
        print(self.model.names)  # Print class names to verify
        # Name of the class to detect
        self.worker_class_name = 'Worker'

    def image_callback(self, msg):
        # Convert ROS Image to OpenCV image
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        # --- Preprocessing: Contrast & Sharpening ---
        alpha = 1.5  # Contrast
        beta = 0     # Brightness
        adjusted = cv2.convertScaleAbs(cv_image, alpha=alpha, beta=beta)

        # Sharpening
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        sharpened = cv2.filter2D(adjusted, -1, kernel)

        # --- YOLO Inference ---
        results = self.model.predict(sharpened, verbose=False)[0]  # YOLOv8 returns list

        for box, cls_id, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            cls_name = self.model.names[int(cls_id)]
            if cls_name == self.worker_class_name and conf > 0.5:
                x1, y1, x2, y2 = box.int().tolist()
                cv2.rectangle(sharpened, (x1, y1), (x2, y2), (0,0,255), 2)
                # cv2.putText(sharpened, f'{cls_name} {conf:.2f}', (x1, y1-10),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        # Show the frame
        cv2.namedWindow('Worker Detection', cv2.WINDOW_NORMAL)
        cv2.imshow('Worker Detection', sharpened)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = WorkerDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()