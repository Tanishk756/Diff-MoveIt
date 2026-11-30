#!/usr/bin/env python3
"""
MuJoCo Simulation & ROS 2 Bridge Node for Diff-MoveIt.
Runs MuJoCo physics at 500 Hz with gravity compensation, optional interactive 3D viewer,
publishes /joint_states, syncs mocap dynamic obstacle, and tracks certified velocities
from /diff_moveit/safe_joint_velocities.
"""

import json
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import socket
import struct
import time
import numpy as np
import mujoco
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import Float64MultiArray, String
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState, Image
from diff_moveit_msgs.msg import DynamicObstacleState
from diff_moveit_msgs.srv import ResetEnvironment


class MuJoCoSimNode(Node):
    def __init__(self):
        super().__init__('mujoco_sim_node')
        self.declare_parameter('gui', True)
        self.declare_parameter('model_path', '')

        self.use_gui = self.get_parameter('gui').value
        model_path = self.get_parameter('model_path').value
        if not model_path:
            pkg_share = get_package_share_directory('diff_moveit_mujoco')
            model_path = os.path.join(pkg_share, 'models', 'franka_panda_workcell.xml')

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        # Home pose (matches franka_panda ready pose)
        self.home_q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
        self.data.qpos[:7] = self.home_q
        mujoco.mj_forward(self.model, self.data)

        self.target_vel = np.zeros(7, dtype=np.float64)
        self.cmd_vel = np.zeros(7, dtype=np.float64)
        self.target_finger = 0.036
        self.joint_names = [
            'panda_joint1', 'panda_joint2', 'panda_joint3', 'panda_joint4',
            'panda_joint5', 'panda_joint6', 'panda_joint7',
            'panda_finger_joint1', 'panda_finger_joint2'
        ]

        # Dynamic obstacle mocap id & rigid-body peg id
        obs_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'dynamic_obstacle')
        self.obs_mocap_id = self.model.body_mocapid[obs_body_id] if obs_body_id >= 0 else -1
        self.obs_pos = np.array([0.42, 0.0, 0.72], dtype=np.float64)

        peg_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'peg_freejoint')
        self.peg_qpos_adr = self.model.jnt_qposadr[peg_jnt_id] if peg_jnt_id >= 0 else -1
        self.peg_qvel_adr = self.model.jnt_dofadr[peg_jnt_id] if peg_jnt_id >= 0 else -1
        self.peg_home_pose = np.array([0.46, -0.34, 0.455, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # UDP broadcaster for native Windows MuJoCo 3D viewer (bypasses WSLg)
        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_targets = [('127.0.0.1', 19500)]
        try:
            with open('/etc/resolv.conf') as f:
                for line in f:
                    if line.startswith('nameserver'):
                        host_ip = line.split()[1].strip()
                        if host_ip not in ('127.0.0.1', '127.0.0.53'):
                            self.udp_targets.append((host_ip, 19500))
        except Exception:
            pass

        # ROS 2 Pub/Sub/Srv
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.peg_pub = self.create_publisher(PoseStamped, '/diff_moveit/peg_pose', 10)
        self.cam_pub = self.create_publisher(Image, '/wrist_camera/image', 5)
        self.depth_pub = self.create_publisher(Image, '/wrist_camera/depth', 5)
        self.vel_sub = self.create_subscription(
            Float64MultiArray, '/diff_moveit/safe_joint_velocities', self.on_vel_cmd, 10)
        self.obs_sub = self.create_subscription(
            DynamicObstacleState, '/diff_moveit/dynamic_obstacle', self.on_obstacle, 10)
        self.status_sub = self.create_subscription(
            String, '/diff_moveit/task_status', self.on_task_status, 10)
        self.reset_srv = self.create_service(
            ResetEnvironment, '/diff_moveit/reset_environment', self.on_reset)

        self.viewer = None
        if self.use_gui:
            try:
                from mujoco import viewer as mj_viewer
                self.viewer = mj_viewer.launch_passive(self.model, self.data)
                self.viewer.cam.azimuth = 135.0
                self.viewer.cam.elevation = -22.0
                self.viewer.cam.distance = 1.9
                self.viewer.cam.lookat[:] = [0.35, 0.0, 0.58]
                self.get_logger().info("MuJoCo interactive 3D viewer launched.")
            except Exception as e:
                self.get_logger().warn(f"MuJoCo GUI unavailable ({e}), running headless.")
                self.viewer = None

        self.cam_renderer = None
        self.depth_renderer = None
        try:
            self.cam_renderer = mujoco.Renderer(self.model, height=64, width=64)
            self.depth_renderer = mujoco.Renderer(self.model, height=64, width=64)
            self.depth_renderer.enable_depth_rendering()
            self.get_logger().info("MuJoCo EGL wrist_cam RGB-D renderer initialized.")
        except Exception as e:
            self.get_logger().warn(f"MuJoCo wrist_cam renderer unavailable ({e}).")

        self.step_counter = 0
        self.timer = self.create_timer(0.002, self.sim_step)  # 500 Hz
        self.get_logger().info(f"MuJoCo Sim Node initialized at 500 Hz using {model_path}")

    def on_vel_cmd(self, msg: Float64MultiArray):
        if len(msg.data) >= 7:
            self.target_vel[:] = msg.data[:7]

    def on_obstacle(self, msg: DynamicObstacleState):
        self.obs_pos[:] = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]
        if self.obs_mocap_id >= 0:
            self.data.mocap_pos[self.obs_mocap_id] = self.obs_pos

    def on_task_status(self, msg: String):
        try:
            data = json.loads(msg.data)
            if "grasp" in data:
                self.target_finger = 0.005 if data["grasp"] else 0.038
            else:
                phase = data.get("phase", 1)
                self.target_finger = 0.005 if phase in (3, 4) else 0.038
        except Exception:
            pass

    def on_reset(self, req: ResetEnvironment.Request, res: ResetEnvironment.Response):
        self.data.qpos[:7] = self.home_q
        self.data.qvel[:7] = 0.0
        if self.peg_qpos_adr >= 0:
            self.data.qpos[self.peg_qpos_adr:self.peg_qpos_adr + 7] = self.peg_home_pose
            self.data.qvel[self.peg_qvel_adr:self.peg_qvel_adr + 6] = 0.0
        self.target_vel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        res.success = True
        res.initial_distance_to_target = 0.42
        res.message = f"MuJoCo reset complete for trial {req.trial_index} ({req.experiment_scenario})"
        return res

    def sim_step(self):
        # Smooth 500 Hz velocity low-pass filter + gravity compensation + gripper actuation
        self.cmd_vel = 0.35 * self.target_vel + 0.65 * self.cmd_vel
        self.data.qfrc_applied[:7] = self.data.qfrc_bias[:7]
        self.data.ctrl[:7] = self.cmd_vel
        if self.model.nu >= 9:
            self.data.ctrl[7] = self.target_finger
            self.data.ctrl[8] = self.target_finger
        mujoco.mj_step(self.model, self.data)

        self.step_counter += 1
        # Publish /joint_states & stream UDP state to Windows viewer at 125 Hz (every 4 steps)
        if self.step_counter % 4 == 0:
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = self.joint_names
            f_pos = list(self.data.qpos[7:9]) if len(self.data.qpos) >= 9 else [0.02, 0.02]
            js.position = list(self.data.qpos[:7]) + f_pos
            js.velocity = list(self.data.qvel[:7]) + [0.0, 0.0]
            self.joint_pub.publish(js)

            if self.peg_qpos_adr >= 0:
                ps = PoseStamped()
                ps.header.stamp = js.header.stamp
                ps.header.frame_id = 'world'
                p = self.data.qpos[self.peg_qpos_adr:self.peg_qpos_adr + 7]
                ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(p[0]), float(p[1]), float(p[2])
                ps.pose.orientation.w, ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z = float(p[3]), float(p[4]), float(p[5]), float(p[6])
                self.peg_pub.publish(ps)

            peg_arr = self.data.qpos[self.peg_qpos_adr:self.peg_qpos_adr + 7] if self.peg_qpos_adr >= 0 else self.peg_home_pose
            pkt = struct.pack('19d', *self.data.qpos[:7], *f_pos[:2], *self.obs_pos, *peg_arr)
            for addr in self.udp_targets:
                try:
                    self.udp_sock.sendto(pkt, addr)
                except OSError:
                    pass

        # Publish wrist_cam RGB-D at ~15 Hz (every 33 steps)
        if self.cam_renderer is not None and self.step_counter % 33 == 0:
            stamp = self.get_clock().now().to_msg()
            self.cam_renderer.update_scene(self.data, camera="wrist_cam")
            rgb = self.cam_renderer.render()
            img_msg = Image()
            img_msg.header.stamp = stamp
            img_msg.header.frame_id = 'wrist_camera_optical_frame'
            img_msg.height, img_msg.width = 64, 64
            img_msg.encoding = 'rgb8'
            img_msg.step = 64 * 3
            img_msg.data = rgb.tobytes()
            self.cam_pub.publish(img_msg)
            if self.depth_renderer is not None:
                self.depth_renderer.update_scene(self.data, camera="wrist_cam")
                dm = self.depth_renderer.render()
                du8 = np.clip((dm - 0.05) / 1.45 * 255.0, 0, 255).astype(np.uint8)
                d_msg = Image()
                d_msg.header = img_msg.header
                d_msg.height, d_msg.width = 64, 64
                d_msg.encoding = 'mono8'
                d_msg.step = 64
                d_msg.data = du8.tobytes()
                self.depth_pub.publish(d_msg)

        # Sync passive viewer at ~33 Hz
        if self.viewer is not None and self.step_counter % 15 == 0:
            if self.viewer.is_running():
                self.viewer.sync()


def main(args=None):
    rclpy.init(args=args)
    node = MuJoCoSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
