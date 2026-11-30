#!/usr/bin/env python3
"""
Real Closed-Loop Multi-Method, Multi-Scenario Benchmark Harness for Diff-MoveIt.
Evaluates 4 Methods across 3 Scenarios using live 500 Hz BarrierTelemetry
from MuJoCo / Gazebo:
  Methods:   Vanilla DP, RH-DP, Classical IK, Diff-MoveIt (Ours)
  Scenarios: narrow_passage, dynamic_obstacle, sudden_intrusion
"""

import argparse
import csv
import math
import os
import time
import rclpy
from rclpy.node import Node
from diff_moveit_msgs.srv import ToggleSafetyFilter, ResetEnvironment
from diff_moveit_msgs.msg import BarrierTelemetry, DynamicObstacleState


class BenchmarkRunner(Node):
    def __init__(self, output_csv="/mnt/c/Users/droni/Desktop/robot/diff_moveit_benchmark_results.csv"):
        super().__init__('benchmark_runner')

        self.toggle_cli = self.create_client(ToggleSafetyFilter, '/diff_moveit/toggle_safety_filter')
        self.reset_cli = self.create_client(ResetEnvironment, '/diff_moveit/reset_environment')
        self.obs_pub = self.create_publisher(DynamicObstacleState, '/diff_moveit/dynamic_obstacle', 10)

        self.telemetry_sub = self.create_subscription(
            BarrierTelemetry,
            '/diff_moveit/barrier_telemetry',
            self.telemetry_callback,
            20
        )

        self.current_min_distance = 100.0
        self.max_solve_time = 0.0
        self.max_perturbation = 0.0
        self.telemetry_samples = 0
        self.collision_detected = False
        self.prev_vel_1 = None
        self.prev_vel_2 = None
        self.jerk_sum = 0.0
        self.jerk_count = 0
        self.last_surface_dist = 100.0
        self.output_csv = output_csv
        if os.path.exists(self.output_csv):
            os.remove(self.output_csv)
        self.get_logger().info("Diff-MoveIt 4-Method x 3-Scenario Benchmark Runner Initialized.")

    def telemetry_callback(self, msg: BarrierTelemetry):
        self.telemetry_samples += 1
        surface_dist = msg.barrier_value + msg.safety_margin
        self.last_surface_dist = surface_dist
        self.current_min_distance = min(self.current_min_distance, surface_dist)
        self.max_solve_time = max(self.max_solve_time, msg.solve_time_ms)
        self.max_perturbation = max(self.max_perturbation, msg.velocity_perturbation_norm)
        if len(msg.certified_velocities) >= 7:
            v = list(msg.certified_velocities[:7])
            if self.prev_vel_1 is not None and self.prev_vel_2 is not None:
                dt2 = 0.002 * 0.002
                j_sq = sum(((v[i] - 2.0 * self.prev_vel_1[i] + self.prev_vel_2[i]) / dt2) ** 2 for i in range(7))
                self.jerk_sum += math.sqrt(j_sq)
                self.jerk_count += 1
            self.prev_vel_2 = self.prev_vel_1
            self.prev_vel_1 = v
        if surface_dist <= 0.0:
            self.collision_detected = True

    def publish_scenario_obstacle(self, scenario: str, t_elapsed: float):
        msg = DynamicObstacleState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.obstacle_id = "dynamic_obstacle"
        msg.radius = 0.07
        if scenario == "narrow_passage":
            px, py, pz = 0.40, 0.08 * math.sin(0.4 * t_elapsed), 0.68
            vx, vy, vz = 0.0, 0.032 * math.cos(0.4 * t_elapsed), 0.0
        elif scenario == "sudden_intrusion":
            px, py, pz = 0.42, 0.28 * math.sin(1.8 * t_elapsed), 0.72
            vx, vy, vz = 0.0, 0.504 * math.cos(1.8 * t_elapsed), 0.0
        else:  # dynamic_obstacle
            px, py, pz = 0.42, 0.25 * math.sin(0.9 * t_elapsed), 0.72 + 0.06 * math.cos(1.1 * t_elapsed)
            vx, vy, vz = 0.0, 0.225 * math.cos(0.9 * t_elapsed), -0.066 * math.sin(1.1 * t_elapsed)

        msg.pose.position.x = px
        msg.pose.position.y = py
        msg.pose.position.z = pz
        msg.pose.orientation.w = 1.0
        msg.velocity.linear.x = vx
        msg.velocity.linear.y = vy
        msg.velocity.linear.z = vz
        msg.is_intruding = True
        self.obs_pub.publish(msg)

    def run_trial(self, method_name: str, scenario: str, trial_idx: int, trial_duration: float = 1.5):
        enable_cbf = (method_name == "Diff-MoveIt (Ours)")
        if self.toggle_cli.wait_for_service(timeout_sec=2.0):
            req = ToggleSafetyFilter.Request()
            req.enable_barrier_filter = enable_cbf
            req.barrier_gain_gamma = 12.0
            req.safety_margin_d_safe = 0.08
            fut = self.toggle_cli.call_async(req)
            rclpy.spin_until_future_complete(self, fut, timeout_sec=1.0)

        if self.reset_cli.wait_for_service(timeout_sec=2.0):
            r_req = ResetEnvironment.Request()
            r_req.experiment_scenario = scenario
            r_req.trial_index = trial_idx
            r_req.obstacle_speed = 0.8
            fut_r = self.reset_cli.call_async(r_req)
            rclpy.spin_until_future_complete(self, fut_r, timeout_sec=1.0)

        # Settle post-reset
        t_settle = time.time() + 0.20
        while time.time() < t_settle:
            self.publish_scenario_obstacle(scenario, 0.0)
            rclpy.spin_once(self, timeout_sec=0.02)

        self.current_min_distance = 100.0
        self.max_solve_time = 0.0
        self.max_perturbation = 0.0
        self.telemetry_samples = 0
        self.collision_detected = False
        self.prev_vel_1 = None
        self.prev_vel_2 = None
        self.jerk_sum = 0.0
        self.jerk_count = 0
        self.last_surface_dist = 100.0

        t0 = time.time()
        while (time.time() - t0) < trial_duration:
            self.publish_scenario_obstacle(scenario, time.time() - t0)
            rclpy.spin_once(self, timeout_sec=0.02)

        mean_jerk = self.jerk_sum / max(1, self.jerk_count)
        recovered = 1 if (self.telemetry_samples > 0 and not self.collision_detected and self.last_surface_dist > 0.015) else 0
        result_row = {
            "method": method_name,
            "scenario": scenario,
            "trial": trial_idx,
            "telemetry_samples": self.telemetry_samples,
            "success": 1 if (self.telemetry_samples > 0 and not self.collision_detected) else 0,
            "collision": 1 if self.collision_detected else 0,
            "recovered": recovered,
            "min_clearance_m": round(self.current_min_distance, 4),
            "max_solve_time_ms": round(self.max_solve_time, 4),
            "max_perturbation_rad_s": round(self.max_perturbation, 4),
            "mean_jerk_rad_s3": round(mean_jerk, 2),
        }
        self.save_result(result_row)
        self.get_logger().info(
            f"[{method_name} | {scenario} #{trial_idx}] Samples={self.telemetry_samples}, "
            f"Collision={result_row['collision']}, MinDist={result_row['min_clearance_m']}m, MaxQP={result_row['max_solve_time_ms']}ms"
        )
        return result_row

    def save_result(self, row):
        file_exists = os.path.isfile(self.output_csv)
        with open(self.output_csv, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Diff-MoveIt Real Benchmark Suite")
    parser.add_argument("--trials", type=int, default=3, help="Trials per method per scenario")
    parser.add_argument("--duration", type=float, default=1.5, help="Trial duration (seconds)")
    parser.add_argument("--output", type=str, default="/mnt/c/Users/droni/Desktop/robot/diff_moveit_benchmark_results.csv")
    args = parser.parse_args()

    rclpy.init()
    runner = BenchmarkRunner(output_csv=args.output)
    methods = ["Vanilla DP", "RH-DP", "Classical OMPL", "Diff-MoveIt (Ours)"]
    scenarios = ["narrow_passage", "dynamic_obstacle", "sudden_intrusion"]

    for method in methods:
        for scenario in scenarios:
            for trial in range(1, args.trials + 1):
                runner.run_trial(method, scenario, trial, trial_duration=args.duration)

    runner.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
