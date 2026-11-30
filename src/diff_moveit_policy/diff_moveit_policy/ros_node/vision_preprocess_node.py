#!/usr/bin/env python3
"""
RGB-D Vision Preprocessor Node:
Subscribes to /wrist_camera/image, resizes/normalizes to 224x224 for
VisualFeatureEncoder, and publishes /diff_moveit/preprocessed_image.
"""

import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class VisionPreprocessNode(Node):
    def __init__(self):
        super().__init__('vision_preprocess_node')
        self.sub = self.create_subscription(Image, '/wrist_camera/image', self.on_image, 5)
        self.pub = self.create_publisher(Image, '/diff_moveit/preprocessed_image', 5)
        self.get_logger().info("Vision Preprocess Node ready (224x224 RGB-D pipeline).")

    def on_image(self, msg: Image):
        if msg.width <= 0 or msg.height <= 0 or len(msg.data) < msg.width * msg.height * 3:
            return
        img = np.frombuffer(msg.data[:msg.width * msg.height * 3], dtype=np.uint8).reshape((msg.height, msg.width, 3))
        resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        out = Image()
        out.header = msg.header
        out.height = 224
        out.width = 224
        out.encoding = 'rgb8'
        out.step = 224 * 3
        out.data = resized.tobytes()
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = VisionPreprocessNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
