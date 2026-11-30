#!/usr/bin/env python3
"""
Dynamic Obstacle Publisher & Gazebo Pose Synchronizer:
Publishes ground-truth DynamicObstacleState at 50 Hz on /diff_moveit/dynamic_obstacle
for both Ignition Gazebo and MuJoCo CBF controllers + RViz 2 visualization.
Optionally updates the Gazebo model pose asynchronously when Gazebo is running.
"""

import math
import subprocess
import time
import rclpy
from rclpy.node import Node
from diff_moveit_msgs.msg import DynamicObstacleState


class DynamicObstacleNode(Node):
    def __init__(self):
        super().__init__('dynamic_obstacle_node')
        self.declare_parameter('update_gazebo', True)
        self.declare_parameter('obstacle_speed', 0.8)
        self.declare_parameter('radius', 0.07)

        self.update_gazebo = self.get_parameter('update_gazebo').value
        self.omega = self.get_parameter('obstacle_speed').value
        self.radius = self.get_parameter('radius').value

        self.pub = self.create_publisher(DynamicObstacleState, '/diff_moveit/dynamic_obstacle', 10)
        self.start_time = time.time()
        self.step_count = 0
        self._gz_proc = None

        self.timer = self.create_timer(0.02, self.tick)  # 50 Hz
        self.get_logger().info(f"Dynamic Obstacle Node active at 50 Hz (radius={self.radius:.2f}m, update_gazebo={self.update_gazebo}).")

    def tick(self):
        t = time.time() - self.start_time
        # Parametric cross-workspace intrusion trajectory in world frame
        px = 0.66
        py = 0.12 * math.cos(self.omega * t)
        pz = 0.76 + 0.04 * math.sin(1.2 * self.omega * t)

        vx = 0.0
        vy = -0.12 * self.omega * math.sin(self.omega * t)
        vz = 0.04 * 1.2 * self.omega * math.cos(1.2 * self.omega * t)

        msg = DynamicObstacleState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.obstacle_id = "dynamic_obstacle"
        msg.pose.position.x = px
        msg.pose.position.y = py
        msg.pose.position.z = pz
        msg.pose.orientation.w = 1.0
        msg.velocity.linear.x = vx
        msg.velocity.linear.y = vy
        msg.velocity.linear.z = vz
        msg.radius = self.radius
        msg.is_intruding = (abs(py) < 0.22)
        self.pub.publish(msg)

        # Periodically sync Ignition Gazebo visual/collision pose (~10 Hz, non-blocking)
        self.step_count += 1
        if self.update_gazebo and (self.step_count % 5 == 0):
            if self._gz_proc is None or self._gz_proc.poll() is not None:
                req = f'name: "dynamic_obstacle", position: {{x: {px:.4f}, y: {py:.4f}, z: {pz:.4f}}}'
                self._gz_proc = subprocess.Popen(
                    ["ign", "service", "-s", "/world/tabletop_assembly_world/set_pose",
                     "--reqtype", "ignition.msgs.Pose", "--reptype", "ignition.msgs.Boolean",
                     "--timeout", "100", "--req", req],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )


def main(args=None):
    rclpy.init(args=args)
    node = DynamicObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
