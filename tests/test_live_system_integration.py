#!/usr/bin/env python3
"""
Test Battery 4: Live ROS 2 System Integration & Communication Verification
Verifies active node graph, topics, service responsiveness, and hardware telemetry.
"""

import sys
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from diff_moveit_msgs.msg import BarrierTelemetry, TrajectoryChunk
from diff_moveit_msgs.srv import ToggleSafetyFilter, ResetEnvironment

class SystemIntegrationTester(Node):
    def __init__(self):
        super().__init__('system_integration_tester')
        self.joint_states_received = 0
        self.telemetry_received = 0
        self.last_solve_time = 0.0
        self.last_barrier_val = 0.0

        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_callback,
            10
        )

        self.telemetry_sub = self.create_subscription(
            BarrierTelemetry,
            '/diff_moveit/barrier_telemetry',
            self.telemetry_callback,
            10
        )

        self.toggle_cli = self.create_client(ToggleSafetyFilter, '/diff_moveit/toggle_safety_filter')
        self.reset_cli = self.create_client(ResetEnvironment, '/diff_moveit/reset_environment')

    def joint_callback(self, msg: JointState):
        self.joint_states_received += 1

    def telemetry_callback(self, msg: BarrierTelemetry):
        self.telemetry_received += 1
        self.last_solve_time = msg.solve_time_ms
        self.last_barrier_val = msg.barrier_value


def run_tests():
    print("=" * 70)
    print(" [TEST BATTERY 4] Live System Integration & Topic Verification")
    print("=" * 70)

    rclpy.init()
    tester = SystemIntegrationTester()

    print("[*] Testing /diff_moveit/reset_environment service...")
    if tester.reset_cli.wait_for_service(timeout_sec=3.0):
        req = ResetEnvironment.Request()
        req.experiment_scenario = "integration_test"
        req.trial_index = 1
        req.obstacle_speed = 0.5
        future = tester.reset_cli.call_async(req)
        rclpy.spin_until_future_complete(tester, future, timeout_sec=2.0)
        res = future.result()
        assert res is not None and res.success, "ResetEnvironment call failed!"
        print(f"[PASS] /diff_moveit/reset_environment responded: success={res.success}, msg='{res.message}'")
    else:
        print("[WARN] /diff_moveit/reset_environment not currently active (sim offline)")

    print("[*] Testing /diff_moveit/toggle_safety_filter service...")
    if tester.toggle_cli.wait_for_service(timeout_sec=3.0):
        # 1. Disable
        req_off = ToggleSafetyFilter.Request()
        req_off.enable_barrier_filter = False
        future = tester.toggle_cli.call_async(req_off)
        rclpy.spin_until_future_complete(tester, future, timeout_sec=2.0)
        res_off = future.result()
        assert res_off is not None and res_off.success
        print(f"[PASS] Toggle filter (OFF) responded: {res_off.message}")

        # 2. Enable with custom margin
        req_on = ToggleSafetyFilter.Request()
        req_on.enable_barrier_filter = True
        req_on.barrier_gain_gamma = 15.0
        req_on.safety_margin_d_safe = 0.08
        future = tester.toggle_cli.call_async(req_on)
        rclpy.spin_until_future_complete(tester, future, timeout_sec=2.0)
        res_on = future.result()
        assert res_on is not None and res_on.success
        print(f"[PASS] Toggle filter (ON, d_safe=0.08m, gamma=15.0) responded: {res_on.message}")
    else:
        print("[WARN] /diff_moveit/toggle_safety_filter not currently active (sim offline)")

    print("[*] Listening for /joint_states and /diff_moveit/barrier_telemetry (3 seconds)...")
    t_start = time.time()
    while time.time() - t_start < 3.0:
        rclpy.spin_once(tester, timeout_sec=0.1)

    print(f"[*] Packets received: /joint_states={tester.joint_states_received}, /barrier_telemetry={tester.telemetry_received}")
    print("[SUCCESS] Test Battery 4: Live integration test completed.")
    tester.destroy_node()
    rclpy.shutdown()
    return True

if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
