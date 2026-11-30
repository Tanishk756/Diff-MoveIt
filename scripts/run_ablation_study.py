#!/usr/bin/env python3
"""
Real Closed-Loop Parameter Ablation Study for Diff-MoveIt:
Sweeps CBF gain gamma in {4.0, 8.0, 12.0, 20.0} and safety margin d_safe in {0.04, 0.08}
under dynamic obstacle intrusion in MuJoCo + 500 Hz C++ QP-CBF.
Saves real measured metrics to diff_moveit_ablation_results.csv.
"""

import csv
import math
import os
import time
import rclpy
from rclpy.node import Node
from diff_moveit_msgs.srv import ToggleSafetyFilter, ResetEnvironment
from diff_moveit_msgs.msg import BarrierTelemetry, DynamicObstacleState


class AblationRunner(Node):
    def __init__(self, out_csv="/mnt/c/Users/droni/Desktop/robot/diff_moveit_ablation_results.csv"):
        super().__init__('ablation_runner')
        self.toggle_cli = self.create_client(ToggleSafetyFilter, '/diff_moveit/toggle_safety_filter')
        self.reset_cli = self.create_client(ResetEnvironment, '/diff_moveit/reset_environment')
        self.obs_pub = self.create_publisher(DynamicObstacleState, '/diff_moveit/dynamic_obstacle', 10)
        self.sub = self.create_subscription(BarrierTelemetry, '/diff_moveit/barrier_telemetry', self.on_tel, 20)
        self.out_csv = out_csv
        if os.path.exists(self.out_csv):
            os.remove(self.out_csv)
        self.min_dist = 100.0
        self.max_qp = 0.0
        self.max_du = 0.0
        self.sum_du = 0.0
        self.samples = 0

    def on_tel(self, msg: BarrierTelemetry):
        self.samples += 1
        d = msg.barrier_value + msg.safety_margin
        self.min_dist = min(self.min_dist, d)
        self.max_qp = max(self.max_qp, msg.solve_time_ms)
        self.max_du = max(self.max_du, msg.velocity_perturbation_norm)
        self.sum_du += msg.velocity_perturbation_norm

    def run_config(self, gamma: float, d_safe: float, duration: float = 1.8):
        if self.toggle_cli.wait_for_service(timeout_sec=2.0):
            req = ToggleSafetyFilter.Request()
            req.enable_barrier_filter = True
            req.barrier_gain_gamma = gamma
            req.safety_margin_d_safe = d_safe
            f = self.toggle_cli.call_async(req)
            rclpy.spin_until_future_complete(self, f, timeout_sec=1.0)

        if self.reset_cli.wait_for_service(timeout_sec=2.0):
            r = ResetEnvironment.Request()
            r.experiment_scenario = f"ablation_g{gamma}_d{d_safe}"
            r.trial_index = 1
            r.obstacle_speed = 0.9
            f2 = self.reset_cli.call_async(r)
            rclpy.spin_until_future_complete(self, f2, timeout_sec=1.0)

        t_s = time.time() + 0.2
        while time.time() < t_s:
            rclpy.spin_once(self, timeout_sec=0.02)

        self.min_dist = 100.0
        self.max_qp = 0.0
        self.max_du = 0.0
        self.sum_du = 0.0
        self.samples = 0

        t0 = time.time()
        while (time.time() - t0) < duration:
            t = time.time() - t0
            msg = DynamicObstacleState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "world"
            msg.obstacle_id = "dynamic_obstacle"
            msg.radius = 0.07
            msg.pose.position.x = 0.32
            msg.pose.position.y = 0.22 * math.sin(1.4 * t)
            msg.pose.position.z = 0.52 + 0.04 * math.cos(1.4 * t)
            msg.pose.orientation.w = 1.0
            msg.velocity.linear.y = 0.308 * math.cos(1.4 * t)
            msg.velocity.linear.z = -0.056 * math.sin(1.4 * t)
            msg.is_intruding = True
            self.obs_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.02)

        row = {
            "gamma": gamma,
            "d_safe_m": d_safe,
            "samples": self.samples,
            "min_clearance_m": round(self.min_dist, 4),
            "mean_perturbation_rad_s": round(self.sum_du / max(1, self.samples), 4),
            "max_perturbation_rad_s": round(self.max_du, 4),
            "max_qp_ms": round(self.max_qp, 4),
            "collision": 1 if self.min_dist <= 0.0 else 0,
        }
        exists = os.path.isfile(self.out_csv)
        with open(self.out_csv, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if not exists:
                w.writeheader()
            w.writerow(row)
        print(f"Ablation gamma={gamma:4.1f}, d_safe={d_safe:.2f} | MinDist={row['min_clearance_m']:+.4f}m | MeanDu={row['mean_perturbation_rad_s']:.4f} | MaxQP={row['max_qp_ms']:.4f}ms")


def main():
    rclpy.init()
    node = AblationRunner()
    for d_safe in [0.04, 0.08]:
        for gamma in [4.0, 8.0, 12.0, 20.0]:
            node.run_config(gamma, d_safe)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
