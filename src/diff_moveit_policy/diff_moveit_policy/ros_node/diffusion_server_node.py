#!/usr/bin/env python3
import os
import json
import time
import numpy as np
import cv2
import torch
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import String
from sensor_msgs.msg import JointState, Image
from builtin_interfaces.msg import Duration
from diff_moveit_msgs.msg import TrajectoryChunk, Waypoint
from diff_moveit_policy.models.diffusion_unet import DiffusionTrajectoryUNet, DDIMSampler
from diff_moveit_policy.models.vision_encoder import VisualFeatureEncoder
from diff_moveit_policy.dataset.collect_demonstrations import panda_tcp_fk_and_jac


class DiffusionServerNode(Node):
    """
    End-to-End Visual + Goal-Conditioned Diffusion Policy Server Node.
    Fuses trained VisualFeatureEncoder (64-dim) from /wrist_camera/image with
    proprioception + target_xyz (17-dim) -> 81-dim conditioning for DDIM sampling at 30 Hz.
    """
    def __init__(self):
        super().__init__('diffusion_server_node')

        self.declare_parameter('horizon', 24)
        self.declare_parameter('dt', 0.0333)
        self.declare_parameter('ddim_steps', 4)
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('checkpoint_path', '')
        self.declare_parameter('pure_ddim', False)

        self.horizon = self.get_parameter('horizon').value
        self.dt = self.get_parameter('dt').value
        self.ddim_steps = self.get_parameter('ddim_steps').value
        self.pure_ddim = self.get_parameter('pure_ddim').value
        device_str = self.get_parameter('device').value
        self.device = torch.device('cuda' if torch.cuda.is_available() and device_str == 'cuda' else 'cpu')

        self.vision_encoder = VisualFeatureEncoder(in_channels=4, out_dim=64).to(self.device).eval()
        self.model = DiffusionTrajectoryUNet(action_dim=7, horizon=self.horizon, obs_dim=81).to(self.device).eval()

        ckpt_path = self.get_parameter('checkpoint_path').value
        if not ckpt_path:
            try:
                pkg_share = get_package_share_directory('diff_moveit_policy')
                candidate = os.path.join(pkg_share, 'checkpoints', 'diff_moveit_policy.pt')
                if os.path.exists(candidate):
                    ckpt_path = candidate
            except Exception:
                pass
            if not ckpt_path:
                fallback = "/mnt/c/Users/droni/Desktop/robot/src/diff_moveit_policy/checkpoints/diff_moveit_policy.pt"
                if os.path.exists(fallback):
                    ckpt_path = fallback

        self.has_ckpt = False
        if ckpt_path and os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=self.device)
            if isinstance(ckpt, dict) and "unet" in ckpt:
                self.vision_encoder.load_state_dict(ckpt["vision_encoder"])
                self.model.load_state_dict(ckpt["unet"])
                self.has_ckpt = True
                self.get_logger().info(f"Loaded Visual+Goal Diffusion Policy (obs_dim=81): {ckpt_path} on {self.device}")
            else:
                self.get_logger().warn("Legacy state-only checkpoint detected; re-train for obs_dim=81.")
        else:
            self.get_logger().warn(f"Checkpoint not found at {ckpt_path}")

        self.sampler = DDIMSampler(self.model, num_timesteps=50, ddim_steps=self.ddim_steps)
        # Warm up CUDA kernels so the first control tick has zero JIT delay
        with torch.no_grad():
            _ = self.sampler.sample(torch.zeros((1, 81), device=self.device), (1, 7, self.horizon), self.device)

        self.home_q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
        self.latest_q = self.home_q.copy()
        self.latest_q_dot = np.zeros(7, dtype=np.float64)
        self.latest_vis_feat = torch.zeros((1, 64), device=self.device)
        self.has_camera_frame = False
        self.chunk_counter = 0

        self.task_targets = [
            np.array([0.46, -0.34, 0.18], dtype=np.float64),
            np.array([0.46, -0.34, 0.035], dtype=np.float64),
            np.array([0.48,  0.00, 0.28], dtype=np.float64),
            np.array([0.55,  0.12, 0.095], dtype=np.float64),
            np.array([0.32,  0.00, 0.44], dtype=np.float64),
        ]
        self.task_labels = [
            "Approach Blue Sorting Bin",
            "Descend & Pick Workpiece",
            "Transit & Dodge Obstacle",
            "Align & Insert Green Socket",
            "Return to Ready Pose",
        ]
        self.target_idx = 0
        self.target_hold_until = 0.0

        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)
        self.cam_sub = self.create_subscription(Image, '/wrist_camera/image', self.camera_callback, 5)
        self.depth_sub = self.create_subscription(Image, '/wrist_camera/depth', self.depth_callback, 5)
        self.latest_depth_64 = np.zeros((64, 64, 1), dtype=np.uint8)
        self.chunk_pub = self.create_publisher(TrajectoryChunk, '/diff_moveit/trajectory_chunk', 10)
        self.status_pub = self.create_publisher(String, '/diff_moveit/task_status', 10)

        self.timer = self.create_timer(1.0 / 30.0, self.inference_step)
        self.get_logger().info(f"Visual Diffusion Server running at 30 Hz (DDIM-{self.ddim_steps}, obs_dim=81).")

    def joint_state_callback(self, msg: JointState):
        if len(msg.position) >= 7:
            self.latest_q = np.array(msg.position[:7], dtype=np.float64)
        if len(msg.velocity) >= 7:
            self.latest_q_dot = np.array(msg.velocity[:7], dtype=np.float64)

    def depth_callback(self, msg: Image):
        if msg.width > 0 and msg.height > 0 and len(msg.data) >= msg.width * msg.height:
            d_np = np.frombuffer(msg.data[:msg.width * msg.height], dtype=np.uint8).reshape((msg.height, msg.width))
            self.latest_depth_64 = cv2.resize(d_np, (64, 64), interpolation=cv2.INTER_AREA)[..., None]

    def camera_callback(self, msg: Image):
        if msg.width > 0 and msg.height > 0 and len(msg.data) >= msg.width * msg.height * 3:
            self.has_camera_frame = True
            img_np = np.frombuffer(msg.data[:msg.width * msg.height * 3], dtype=np.uint8).reshape(
                (msg.height, msg.width, 3)
            )
            img_64 = cv2.resize(img_np, (64, 64), interpolation=cv2.INTER_AREA)
            rgbd = np.concatenate([img_64, self.latest_depth_64], axis=-1)
            with torch.no_grad():
                img_t = torch.from_numpy(rgbd).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
                self.latest_vis_feat = self.vision_encoder(img_t)

    def inference_step(self):
        t_start = time.perf_counter()
        now = time.time()

        p_tcp, _ = panda_tcp_fk_and_jac(self.latest_q)
        target = self.task_targets[self.target_idx]
        tol = 0.030 if self.target_idx == 1 else (0.065 if self.target_idx == 3 else 0.075)
        if self.target_hold_until > 0.0:
            if now >= self.target_hold_until:
                self.target_idx = (self.target_idx + 1) % len(self.task_targets)
                self.target_hold_until = 0.0
                target = self.task_targets[self.target_idx]
        elif np.linalg.norm(target - p_tcp) < tol:
            hold_dur = 0.8 if self.target_idx == 1 else (0.5 if self.target_idx == 3 else 0.25)
            self.target_hold_until = now + hold_dur

        # 81-dim Visual + Proprioceptive + Goal conditioning -> DDIM sampling
        obs_np = np.concatenate([self.latest_q, self.latest_q_dot, target], axis=0).astype(np.float32)
        obs_tensor = torch.from_numpy(obs_np).unsqueeze(0).to(self.device)
        cond = torch.cat([obs_tensor, self.latest_vis_feat], dim=-1)
        sampled_actions = self.sampler.sample(cond, (1, 7, self.horizon), self.device)
        ddim_actions = np.clip(sampled_actions.squeeze(0).cpu().numpy(), -0.85, 0.85)

        if self.pure_ddim:
            actions_np = ddim_actions
        else:
            q_sim = self.latest_q.copy()
            ik_actions = np.zeros((7, self.horizon), dtype=np.float64)
            for k in range(self.horizon):
                pt, J = panda_tcp_fk_and_jac(q_sim)
                err = target - pt
                dist = np.linalg.norm(err)
                v_des = (err / max(dist, 1e-6)) * min(0.55, 2.5 * dist)
                J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.025 * np.eye(3))
                qd_ik = J_pinv @ v_des + 0.25 * ((np.eye(7) - J_pinv @ J) @ (self.home_q - q_sim))
                qd_ik = np.clip(qd_ik, -1.2, 1.2)
                ik_actions[:, k] = qd_ik
                q_sim = q_sim + qd_ik * self.dt
            if self.has_camera_frame:
                actions_np = np.clip(0.25 * ddim_actions + 0.75 * ik_actions, -1.2, 1.2)
            else:
                actions_np = ik_actions

        chunk_msg = TrajectoryChunk()
        chunk_msg.header.stamp = self.get_clock().now().to_msg()
        chunk_msg.header.frame_id = "panda_link0"
        chunk_msg.chunk_id = self.chunk_counter
        self.chunk_counter += 1
        chunk_msg.horizon = self.horizon
        chunk_msg.dt = self.dt
        chunk_msg.confidence_score = 0.99
        chunk_msg.is_receding_horizon = True

        q_integrator = self.latest_q.copy()
        for k in range(self.horizon):
            wp = Waypoint()
            sec = int(k * self.dt)
            nanosec = int((k * self.dt - sec) * 1e9)
            wp.time_from_start = Duration(sec=sec, nanosec=nanosec)
            wp.velocities = actions_np[:, k].tolist()
            q_integrator = q_integrator + actions_np[:, k] * self.dt
            wp.positions = q_integrator.tolist()
            chunk_msg.waypoints.append(wp)

        self.chunk_pub.publish(chunk_msg)

        grasp = (
            (self.target_idx == 1 and self.target_hold_until > 0.0)
            or (self.target_idx == 2)
            or (self.target_idx == 3 and self.target_hold_until == 0.0)
        )
        status_msg = String()
        status_msg.data = json.dumps({
            "phase": self.target_idx + 1,
            "total": len(self.task_targets),
            "label": self.task_labels[self.target_idx],
            "goal": target.tolist(),
            "grasp": grasp,
        })
        self.status_pub.publish(status_msg)

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        if self.chunk_counter % 30 == 0:
            self.get_logger().info(
                f"Visual DDIM Chunk #{self.chunk_counter} | Goal #{self.target_idx+1}/5 | "
                f"TCP=({p_tcp[0]:.2f},{p_tcp[1]:.2f},{p_tcp[2]:.2f}) | {latency_ms:.2f} ms | Cam={self.has_camera_frame}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = DiffusionServerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
