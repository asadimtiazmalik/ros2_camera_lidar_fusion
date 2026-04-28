from cv_bridge import CvBridge
import cv2
import numpy as np

class SafeCvBridge(CvBridge):
    def imgmsg_to_cv2(self, img_msg, desired_encoding="passthrough"):
        # Forcefully handle encoding issues
        if img_msg.encoding.lower() in ["bgr8", "rgb8"]:
            dtype = np.uint8
            channels = 3
        elif img_msg.encoding.lower() in ["mono8"]:
            dtype = np.uint8
            channels = 1
        elif img_msg.encoding.lower() in ["mono16"]:
            dtype = np.uint16
            channels = 1
        else:
            # fallback if unsupported encoding
            dtype = np.uint8
            channels = 3

        # Direct numpy conversion
        img_np = np.ndarray(
            shape=(img_msg.height, img_msg.width, channels),
            dtype=dtype,
            buffer=img_msg.data
        )

        # Handle color ordering (ROS uses RGB, OpenCV uses BGR)
        if img_msg.encoding.lower() == "rgb8":
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        return img_np
