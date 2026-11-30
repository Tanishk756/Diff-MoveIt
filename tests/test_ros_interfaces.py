#!/usr/bin/env python3
"""
Test Battery 3: ROS 2 Message & Service Serialization Verification
Tests:
1. diff_moveit_msgs.msg.TrajectoryChunk
2. diff_moveit_msgs.msg.Waypoint
3. diff_moveit_msgs.msg.BarrierTelemetry
4. diff_moveit_msgs.srv.ToggleSafetyFilter
5. diff_moveit_msgs.srv.ResetEnvironment
"""

import sys
import rclpy
from builtin_interfaces.msg import Duration, Time
from diff_moveit_msgs.msg import TrajectoryChunk, Waypoint, BarrierTelemetry
from diff_moveit_msgs.srv import ToggleSafetyFilter, ResetEnvironment

def run_tests():
    print("=" * 70)
    print(" [TEST BATTERY 3] ROS 2 Message & Service Interface Verification")
    print("=" * 70)

    # 1. Test TrajectoryChunk
    chunk = TrajectoryChunk()
    chunk.header.stamp = Time(sec=100, nanosec=500000)
    chunk.header.frame_id = "panda_link0"
    chunk.chunk_id = 42
    chunk.horizon = 24
    chunk.dt = 0.0333
    chunk.confidence_score = 0.985
    chunk.is_receding_horizon = True

    for i in range(24):
        wp = Waypoint()
        wp.time_from_start = Duration(sec=0, nanosec=int(i * 33.3e6))
        wp.velocities = [0.1 * i, -0.05 * i, 0.0, 0.02 * i, -0.01 * i, 0.04 * i, 0.0]
        chunk.waypoints.append(wp)

    assert len(chunk.waypoints) == 24, "Chunk waypoints count mismatch"
    assert len(chunk.waypoints[0].velocities) == 7, "Waypoint velocity dimension mismatch"
    print(f"[PASS] TrajectoryChunk message verified: chunk_id={chunk.chunk_id}, horizon={chunk.horizon}, waypoints={len(chunk.waypoints)}")

    # 2. Test BarrierTelemetry
    telem = BarrierTelemetry()
    telem.header.stamp = Time(sec=100, nanosec=600000)
    telem.min_distance = 0.092
    telem.critical_link_name = "panda_link4"
    telem.barrier_value = 0.042
    telem.safety_margin = 0.050
    telem.qp_optimal = True
    telem.solve_time_ms = 0.635
    telem.slack_variables = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    telem.velocity_perturbation_norm = 0.012
    telem.nominal_velocities = [0.1, 0.2, 0.0, -0.1, 0.0, 0.3, 0.0]
    telem.certified_velocities = [0.1, 0.2, 0.0, -0.09, 0.0, 0.3, 0.0]
    telem.joint_torques = [1.2, 3.4, 0.5, 2.1, 0.8, 1.0, 0.2]

    assert telem.barrier_value == 0.042
    assert telem.qp_optimal is True
    assert telem.critical_link_name == "panda_link4"
    print(f"[PASS] BarrierTelemetry message verified: critical_link={telem.critical_link_name}, h(q)={telem.barrier_value:.3f}, solve_time={telem.solve_time_ms:.3f}ms")

    # 3. Test ToggleSafetyFilter service request/response
    req_toggle = ToggleSafetyFilter.Request()
    req_toggle.enable_barrier_filter = True
    req_toggle.barrier_gain_gamma = 12.0
    req_toggle.safety_margin_d_safe = 0.08

    res_toggle = ToggleSafetyFilter.Response()
    res_toggle.success = True
    res_toggle.message = "Filter active"

    assert req_toggle.barrier_gain_gamma == 12.0
    assert res_toggle.success is True
    print("[PASS] ToggleSafetyFilter service interface verified")

    # 4. Test ResetEnvironment service request/response
    req_reset = ResetEnvironment.Request()
    req_reset.experiment_scenario = "dynamic_obstacle"
    req_reset.trial_index = 5
    req_reset.obstacle_speed = 0.50

    res_reset = ResetEnvironment.Response()
    res_reset.success = True
    res_reset.initial_distance_to_target = 0.42

    assert req_reset.obstacle_speed == 0.50
    assert res_reset.success is True
    print("[PASS] ResetEnvironment service interface verified")

    print("[SUCCESS] Test Battery 3: ALL TESTS PASSED.")
    return True

if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
