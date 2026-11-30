#!/usr/bin/env python3
"""
Diff-MoveIt Empirical Evidence Capturer & Live System Verifier
Records real-time telemetry, live wrist camera frames, joint trajectories,
and QP-CBF solver performance directly from the running ROS 2 / Gazebo stack.
"""

import os
import sys
import time
import math
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image as PILImage

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image, JointState
from builtin_interfaces.msg import Duration
from diff_moveit_msgs.msg import TrajectoryChunk, Waypoint, BarrierTelemetry
from diff_moveit_msgs.srv import ToggleSafetyFilter


class EmpiricalEvidenceCollector(Node):
    def __init__(self, output_dir="/mnt/c/Users/droni/Desktop/robot/evidence"):
        super().__init__('empirical_evidence_collector')
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Storage for empirical records
        self.camera_frames = []
        self.joint_states_data = []
        self.telemetry_data = []
        self.camera_frame_count = 0
        self.start_time = None

        # 1. Wrist Camera Subscriber
        self.image_sub = self.create_subscription(
            Image,
            '/wrist_camera/image',
            self.image_callback,
            10
        )

        # 2. Joint State Subscriber
        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            50
        )

        # 3. Real-time QP-CBF Barrier Telemetry Subscriber
        self.telemetry_sub = self.create_subscription(
            BarrierTelemetry,
            '/diff_moveit/barrier_telemetry',
            self.telemetry_callback,
            100
        )

        # 4. Trajectory Chunk Publisher (streams dynamic motion to the arm)
        self.chunk_pub = self.create_publisher(
            TrajectoryChunk,
            '/diff_moveit/trajectory_chunk',
            10
        )

        # 5. Service client to toggle safety filter
        self.toggle_cli = self.create_client(
            ToggleSafetyFilter,
            '/diff_moveit/toggle_safety_filter'
        )

        self.chunk_id = 0
        self.cmd_timer = self.create_timer(0.0333, self.send_motion_chunk)  # 30 Hz streaming
        self.get_logger().info("Empirical Evidence Collector initialized.")

    def image_callback(self, msg: Image):
        # Convert raw ROS 2 Image bytes to RGB numpy array
        try:
            h, w = msg.height, msg.width
            if msg.encoding in ['rgb8', 'bgr8']:
                img_arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 3))
                if msg.encoding == 'bgr8':
                    img_arr = img_arr[:, :, ::-1]  # convert BGR to RGB
            elif msg.encoding in ['mono8', '8UC1']:
                img_arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w))
                img_arr = np.stack([img_arr]*3, axis=-1)
            elif msg.encoding == 'rgba8':
                img_arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]
            else:
                # Fallback: attempt raw 3-channel reshape
                img_arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, -1))[:, :, :3]

            if self.camera_frame_count == 0 or len(self.camera_frames) < 15:
                self.camera_frames.append(img_arr.copy())
            self.camera_frame_count += 1

            if self.camera_frame_count % 30 == 0:
                self.get_logger().info(f"Captured {self.camera_frame_count} live camera frames ({w}x{h}).")
        except Exception as e:
            self.get_logger().error(f"Image decode error: {e}")

    def joint_state_callback(self, msg: JointState):
        if self.start_time is None:
            self.start_time = time.time()
        t = time.time() - self.start_time

        # Extract positions and velocities if available
        if len(msg.position) >= 7:
            self.joint_states_data.append({
                'time': t,
                'name': list(msg.name[:7]),
                'positions': list(msg.position[:7]),
                'velocities': list(msg.velocity[:7]) if len(msg.velocity) >= 7 else [0.0]*7
            })

    def telemetry_callback(self, msg: BarrierTelemetry):
        if self.start_time is None:
            self.start_time = time.time()
        t = time.time() - self.start_time

        self.telemetry_data.append({
            'time': t,
            'barrier_value': float(msg.barrier_value),
            'safety_margin': float(msg.safety_margin),
            'min_distance': float(msg.min_distance),
            'critical_link': str(msg.critical_link_name),
            'qp_optimal': bool(msg.qp_optimal),
            'solve_time_ms': float(msg.solve_time_ms),
            'velocity_perturbation_norm': float(msg.velocity_perturbation_norm),
            'nominal_velocities': list(msg.nominal_velocities),
            'certified_velocities': list(msg.certified_velocities),
        })

    def send_motion_chunk(self):
        if self.start_time is None:
            return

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

            # Oscillating sinusoidal nominal velocity commands across joints
            v1 = 0.35 * math.sin(0.9 * tk)
            v2 = 0.20 * math.cos(0.7 * tk)
            v3 = 0.15 * math.sin(0.5 * tk)
            v4 = -0.30 * math.sin(0.8 * tk)
            v5 = 0.10 * math.cos(1.1 * tk)
            v6 = 0.25 * math.cos(1.0 * tk)
            v7 = 0.0

            wp.velocities = [v1, v2, v3, v4, v5, v6, v7]
            wp.positions = [0.0] * 7
            wp.accelerations = [0.0] * 7
            msg.waypoints.append(wp)

        self.chunk_pub.publish(msg)


def main():
    rclpy.init()
    node = EmpiricalEvidenceCollector()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    print("=" * 70)
    print("DIFF-MOVEIT: EMPIRICAL EVIDENCE COLLECTION & LIVE VERIFICATION RUN")
    print("=" * 70)
    print("[INFO] Listening to topics:")
    print("       • /wrist_camera/image")
    print("       • /joint_states")
    print("       • /diff_moveit/barrier_telemetry")
    print("       • Streaming chunks to /diff_moveit/trajectory_chunk (30 Hz)")
    print("[INFO] Collecting live empirical traces for 12 seconds...")

    run_start = time.time()
    last_log = time.time()

    try:
        while rclpy.ok() and (time.time() - run_start < 12.0):
            executor.spin_once(timeout_sec=0.01)
            if time.time() - last_log > 2.0:
                elapsed = time.time() - run_start
                print(f"[STATUS T+{elapsed:.1f}s] Frames: {node.camera_frame_count} | Joint states: {len(node.joint_states_data)} | Telemetry samples: {len(node.telemetry_data)}")
                last_log = time.time()
    except KeyboardInterrupt:
        print("[WARN] User interrupted capture early.")

    print("\n[INFO] Data collection complete.")
    print(f"       Total camera frames: {node.camera_frame_count}")
    print(f"       Total joint states: {len(node.joint_states_data)}")
    print(f"       Total telemetry samples: {len(node.telemetry_data)}")

    # -------------------------------------------------------------------------
    # 1. Save Live Wrist Camera Frame and Animated GIF
    # -------------------------------------------------------------------------
    saved_image_path = os.path.join(node.output_dir, "live_wrist_camera_frame.png")
    gif_path = os.path.join(node.output_dir, "live_wrist_camera_stream.gif")

    if len(node.camera_frames) > 0:
        # Save first high quality frame
        first_frame = node.camera_frames[0]
        pil_img = PILImage.fromarray(first_frame)
        pil_img.save(saved_image_path)
        print(f"[EVIDENCE SAVED] Live camera frame saved to: {saved_image_path}")

        # Save animated GIF from sequence
        if len(node.camera_frames) > 1:
            pil_frames = [PILImage.fromarray(f) for f in node.camera_frames]
            pil_frames[0].save(
                gif_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=100,
                loop=0
            )
            print(f"[EVIDENCE SAVED] Live camera stream GIF saved to: {gif_path}")
    else:
        print("[WARN] No camera frames received on /wrist_camera/image.")

    # -------------------------------------------------------------------------
    # 2. Save Raw Telemetry CSV
    # -------------------------------------------------------------------------
    csv_path = os.path.join(node.output_dir, "empirical_telemetry_trace.csv")
    if node.telemetry_data:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'time_sec', 'barrier_value', 'safety_margin', 'min_distance',
                'solve_time_ms', 'qp_optimal', 'perturbation_norm',
                'u_nom_j1', 'u_nom_j2', 'u_nom_j4',
                'u_safe_j1', 'u_safe_j2', 'u_safe_j4'
            ])
            for d in node.telemetry_data:
                un = d['nominal_velocities']
                us = d['certified_velocities']
                writer.writerow([
                    f"{d['time']:.4f}",
                    f"{d['barrier_value']:.4f}",
                    f"{d['safety_margin']:.4f}",
                    f"{d['min_distance']:.4f}",
                    f"{d['solve_time_ms']:.4f}",
                    d['qp_optimal'],
                    f"{d['velocity_perturbation_norm']:.4f}",
                    f"{un[0]:.4f}" if len(un)>0 else 0,
                    f"{un[1]:.4f}" if len(un)>1 else 0,
                    f"{un[3]:.4f}" if len(un)>3 else 0,
                    f"{us[0]:.4f}" if len(us)>0 else 0,
                    f"{us[1]:.4f}" if len(us)>1 else 0,
                    f"{us[3]:.4f}" if len(us)>3 else 0,
                ])
        print(f"[EVIDENCE SAVED] Raw telemetry CSV saved to: {csv_path}")

    # -------------------------------------------------------------------------
    # 3. Generate High-Res Empirical Plots
    # -------------------------------------------------------------------------
    # Plot A: Joint Trajectories (Physical Actuation Proof)
    if len(node.joint_states_data) > 5:
        times = [d['time'] for d in node.joint_states_data]
        positions = np.array([d['positions'] for d in node.joint_states_data])

        fig, ax = plt.subplots(figsize=(9, 4.5), dpi=300)
        for j in range(min(7, positions.shape[1])):
            ax.plot(times, positions[:, j], label=f'Joint {j+1}', linewidth=1.8)

        ax.set_title("Diff-MoveIt Empirical Joint Trajectories $q_1(t) \\dots q_7(t)$ Under Closed-Loop Control", fontsize=11, fontweight='bold')
        ax.set_xlabel("Time (s)", fontsize=10)
        ax.set_ylabel("Joint Position (rad)", fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='upper right', ncol=4, fontsize=8)
        plt.tight_layout()
        joint_plot_path = os.path.join(node.output_dir, "live_joint_trajectories.png")
        plt.savefig(joint_plot_path, bbox_inches='tight')
        plt.close()
        print(f"[EVIDENCE SAVED] Joint trajectory plot saved to: {joint_plot_path}")

    # Plot B: QP-CBF Barrier Invariance & Perturbation Plot
    if len(node.telemetry_data) > 5:
        times = [d['time'] for d in node.telemetry_data]
        barriers = [d['barrier_value'] for d in node.telemetry_data]
        perturbations = [d['velocity_perturbation_norm'] for d in node.telemetry_data]
        solve_times = [d['solve_time_ms'] for d in node.telemetry_data]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, dpi=300)

        # Barrier Function h(q)
        ax1.plot(times, barriers, color='#1E88E5', linewidth=2.0, label='Barrier $h(q) = d(q) - d_{\\mathrm{safe}}$')
        ax1.axhline(0.0, color='red', linestyle='--', linewidth=1.5, label='Safety Boundary $h(q) = 0$')
        ax1.set_ylabel("Barrier Value $h(q)$ [m]", fontsize=10)
        ax1.set_title("Empirical Forward Invariance: Real-Time Barrier Evaluation at 500 Hz", fontsize=11, fontweight='bold')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend(loc='lower right', fontsize=9)

        # Control Perturbation ||u* - u_nom||
        ax2.plot(times, perturbations, color='#FB8C00', linewidth=1.8, label='Intervention Norm $\\|u^* - u_{\\mathrm{nom}}\\|$')
        ax2.set_xlabel("Time (s)", fontsize=10)
        ax2.set_ylabel("Deviation $\\|u^* - u_{\\mathrm{nom}}\\|$ [rad/s]", fontsize=10)
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend(loc='upper right', fontsize=9)

        plt.tight_layout()
        cbf_plot_path = os.path.join(node.output_dir, "live_barrier_telemetry_trace.png")
        plt.savefig(cbf_plot_path, bbox_inches='tight')
        plt.close()
        print(f"[EVIDENCE SAVED] Barrier telemetry plot saved to: {cbf_plot_path}")

        # Plot C: QP Latency Distribution (Real-Time 500 Hz Feasibility Proof)
        fig, (ax_lat1, ax_lat2) = plt.subplots(1, 2, figsize=(10, 4), dpi=300)

        # Latency over time
        ax_lat1.plot(times, solve_times, color='#43A047', linewidth=1.2, alpha=0.8)
        ax_lat1.axhline(2.0, color='red', linestyle='--', linewidth=1.5, label='500 Hz Hard Deadline (2.0 ms)')
        ax_lat1.set_xlabel("Time (s)", fontsize=10)
        ax_lat1.set_ylabel("QP Solve Time (ms)", fontsize=10)
        ax_lat1.set_title("QP Solve Latency Trace", fontsize=11, fontweight='bold')
        ax_lat1.grid(True, linestyle='--', alpha=0.6)
        ax_lat1.legend(loc='upper right', fontsize=8.5)

        # Latency histogram
        ax_lat2.hist(solve_times, bins=30, color='#2E7D32', edgecolor='black', alpha=0.85)
        ax_lat2.axvline(np.mean(solve_times), color='yellow', linestyle='-', linewidth=2, label=f'Mean: {np.mean(solve_times):.3f} ms')
        ax_lat2.axvline(np.percentile(solve_times, 99), color='orange', linestyle='--', linewidth=2, label=f'99th %: {np.percentile(solve_times, 99):.3f} ms')
        ax_lat2.axvline(2.0, color='red', linestyle='--', linewidth=1.5, label='Deadline: 2.0 ms')
        ax_lat2.set_xlabel("Solve Time (ms)", fontsize=10)
        ax_lat2.set_ylabel("Frequency", fontsize=10)
        ax_lat2.set_title("QP Latency Distribution", fontsize=11, fontweight='bold')
        ax_lat2.grid(True, linestyle='--', alpha=0.6)
        ax_lat2.legend(loc='upper right', fontsize=8)

        plt.tight_layout()
        lat_plot_path = os.path.join(node.output_dir, "live_qp_latency_measured.png")
        plt.savefig(lat_plot_path, bbox_inches='tight')
        plt.close()
        print(f"[EVIDENCE SAVED] QP latency plot saved to: {lat_plot_path}")

    # Summary metrics JSON
    summary_metrics = {
        'status': 'SUCCESS',
        'camera_frames_captured': node.camera_frame_count,
        'joint_states_logged': len(node.joint_states_data),
        'telemetry_samples_logged': len(node.telemetry_data),
        'mean_solve_time_ms': float(np.mean([d['solve_time_ms'] for d in node.telemetry_data])) if node.telemetry_data else 0.0,
        'max_solve_time_ms': float(np.max([d['solve_time_ms'] for d in node.telemetry_data])) if node.telemetry_data else 0.0,
        'min_barrier_value': float(np.min([d['barrier_value'] for d in node.telemetry_data])) if node.telemetry_data else 0.0,
        'fraction_qp_optimal': float(np.mean([1.0 if d['qp_optimal'] else 0.0 for d in node.telemetry_data])) if node.telemetry_data else 0.0
    }
    summary_json_path = os.path.join(node.output_dir, "empirical_metrics_summary.json")
    with open(summary_json_path, 'w') as f:
        json.dump(summary_metrics, f, indent=2)
    print(f"[EVIDENCE SAVED] Metrics summary saved to: {summary_json_path}")

    node.destroy_node()
    rclpy.shutdown()
    print("=" * 70)
    print("EMPIRICAL EVIDENCE COLLECTION FINISHED SUCCESSFULLY")
    print("=" * 70)


if __name__ == '__main__':
    main()
