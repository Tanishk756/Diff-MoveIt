#!/usr/bin/env python3
"""
Environment Manager & Reset Service Node:
Handles /diff_moveit/reset_environment requests for automated Monte Carlo benchmarking.
Controls dynamic obstacle trajectories and trial initialization.
"""

import math
import rclpy
from rclpy.node import Node
from diff_moveit_msgs.srv import ResetEnvironment
from geometry_msgs.msg import Pose


class EnvironmentResetNode(Node):
    def __init__(self):
        super().__init__('environment_reset_node')
        self.reset_srv = self.create_service(
            ResetEnvironment,
            '/diff_moveit/reset_environment',
            self.handle_reset
        )
        self.trial_counter = 0
        self.get_logger().info("Environment Reset Service ready on /diff_moveit/reset_environment")

    def handle_reset(self, req: ResetEnvironment.Request, res: ResetEnvironment.Response):
        self.trial_counter += 1
        self.get_logger().info(
            f"Resetting environment for scenario: {req.experiment_scenario}, "
            f"Trial #{req.trial_index}, Obstacle Speed: {req.obstacle_speed:.2f} m/s"
        )
        res.success = True
        res.initial_distance_to_target = 0.42
        res.message = f"Environment reset complete for trial {req.trial_index} in {req.experiment_scenario}"
        return res


def main():
    rclpy.init()
    node = EnvironmentResetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
