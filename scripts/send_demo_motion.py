#!/usr/bin/env python3
"""
Diff-MoveIt Demo Motion Commander:
Publishes continuous trajectory chunks to /diff_moveit/trajectory_chunk
to demonstrate real-time 500 Hz QP-CBF closed-loop arm control.
"""

import time
import math
import numpy as np
import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from diff_moveit_msgs.msg import TrajectoryChunk, Waypoint


class DemoMotionCommander(Node):
    def __init__(self):
        super().__init__('demo_motion_commander')
        self.chunk_pub = self.create_publisher(
            TrajectoryChunk,
            '/diff_moveit/trajectory_chunk',
            10
        )
        self.timer = self.create_timer(0.033, self.publish_chunk)  # 30 Hz
        self.start_time = time.time()
        self.chunk_id = 0
        self.get_logger().info("Demo Motion Commander started at 30 Hz.")
        self.get_logger().info("Streaming smooth sinusoidal joint trajectories to /diff_moveit/trajectory_chunk...")

    def publish_chunk(self):
        t = time.time() - self.start_time
        horizon = 24
        dt = 0.0333

        msg = TrajectoryChunk()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "panda_link0"
        msg.chunk_id = self.chunk_id
        self.chunk_id += 1
        msg.horizon = horizon
        msg.dt = dt
        msg.confidence_score = 0.99
        msg.is_receding_horizon = True

        for k in range(horizon):
            tk = t + k * dt
            wp = Waypoint()
            sec = int(k * dt)
            nanosec = int((k * dt - sec) * 1e9)
            wp.time_from_start = Duration(sec=sec, nanosec=nanosec)

            # Generate smooth sinusoidal joint velocities for joints 1, 2, 4, 6
            v1 = 0.25 * math.sin(0.8 * tk)
            v2 = 0.15 * math.cos(0.6 * tk)
            v3 = 0.0
            v4 = -0.20 * math.sin(0.7 * tk)
            v5 = 0.0
            v6 = 0.20 * math.cos(0.9 * tk)
            v7 = 0.0

            wp.velocities = [v1, v2, v3, v4, v5, v6, v7]
            msg.waypoints.append(wp)

        self.chunk_pub.publish(msg)


def main():
    rclpy.init()
    node = DemoMotionCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Demo Motion Commander stopped.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
