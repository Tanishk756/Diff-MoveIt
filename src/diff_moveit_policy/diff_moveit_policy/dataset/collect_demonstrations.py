#!/usr/bin/env python3
"""
End-to-End Visual + Goal-Conditioned Expert Demonstration Generator.
Renders real 64x64 wrist_cam RGB images from MuJoCo alongside [q(7), q_dot(7), target_xyz(3)] (17-dim)
and future 24-step velocity action chunks (7, 24) across all 5 tabletop assembly waypoints.
"""

import os
import math
import numpy as np


def _rot_z(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=np.float64)


def _trans(x, y, z):
    T = np.eye(4, dtype=np.float64)
    T[0, 3], T[1, 3], T[2, 3] = x, y, z
    return T


def panda_tcp_fk_and_jac(q):
    pi2, pi4 = math.pi / 2.0, math.pi / 4.0
    T = np.eye(4, dtype=np.float64)
    jp, jz = [], []

    steps = [
        (_trans(0, 0, 0.333), q[0]),
        (_rot_x(-pi2), q[1]),
        (_trans(0, -0.316, 0) @ _rot_x(pi2), q[2]),
        (_trans(0.0825, 0, 0) @ _rot_x(pi2), q[3]),
        (_trans(-0.0825, 0.384, 0) @ _rot_x(-pi2), q[4]),
        (_rot_x(pi2), q[5]),
        (_trans(0.088, 0, 0) @ _rot_x(pi2), q[6]),
    ]
    for pre, angle in steps:
        T = T @ pre
        jp.append(T[:3, 3].copy())
        jz.append(T[:3, 2].copy())
        T = T @ _rot_z(angle)

    T = T @ _trans(0, 0, 0.107) @ _rot_z(-pi4) @ _trans(0, 0, 0.1034)
    p_tcp = T[:3, 3].copy()

    J = np.zeros((3, 7), dtype=np.float64)
    for j in range(7):
        J[:, j] = np.cross(jz[j], p_tcp - jp[j])
    return p_tcp, J


def generate_demonstrations(num_episodes=300, episode_len=40, horizon=24, dt=0.0333, out_path=None, render_images=True):
    os.environ.setdefault("MUJOCO_GL", "egl")
    rng = np.random.default_rng(42)
    home_q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
    task_targets = [
        np.array([0.46, -0.34, 0.18], dtype=np.float64),
        np.array([0.46, -0.34, 0.055], dtype=np.float64),
        np.array([0.48,  0.00, 0.28], dtype=np.float64),
        np.array([0.55,  0.12, 0.095], dtype=np.float64),
        np.array([0.32,  0.00, 0.44], dtype=np.float64),
    ]

    renderer = None
    mj_model = None
    mj_data = None
    if render_images:
        try:
            import mujoco
            xml_path = "/mnt/c/Users/droni/Desktop/robot/src/diff_moveit_mujoco/models/franka_panda_workcell.xml"
            mj_model = mujoco.MjModel.from_xml_path(xml_path)
            mj_data = mujoco.MjData(mj_model)
            renderer = mujoco.Renderer(mj_model, height=64, width=64)
        except Exception as e:
            print(f"[WARN] MuJoCo Renderer unavailable ({e}); using zero image fallback.")
            renderer = None

    obs_list = []
    img_list = []
    act_list = []

    for ep in range(num_episodes):
        q = home_q + rng.uniform(-0.32, 0.32, size=7)
        base_target = task_targets[ep % len(task_targets)]
        target = base_target + rng.uniform(-0.04, 0.04, size=3)

        traj_q, traj_qd = [], []
        for _ in range(episode_len + horizon):
            p_tcp, J = panda_tcp_fk_and_jac(q)
            err = target - p_tcp
            dist = np.linalg.norm(err)
            v_des = (err / max(dist, 1e-6)) * min(0.35, 1.8 * dist)
            J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.025 * np.eye(3))
            qd_cmd = J_pinv @ v_des + 0.25 * ((np.eye(7) - J_pinv @ J) @ (home_q - q))
            qd_cmd = np.clip(qd_cmd, -0.85, 0.85)
            traj_q.append(q.copy())
            traj_qd.append(qd_cmd.copy())
            q = q + qd_cmd * dt

        traj_q = np.array(traj_q, dtype=np.float32)
        traj_qd = np.array(traj_qd, dtype=np.float32)
        tgt_f32 = target.astype(np.float32)

        for t in range(episode_len):
            obs = np.concatenate([traj_q[t], traj_qd[t], tgt_f32], axis=0)  # (17,)
            act = traj_qd[t:t + horizon].T                                   # (7, horizon)
            obs_list.append(obs)
            act_list.append(act)
            if renderer is not None and (t % 4 == 0):
                import mujoco
                mj_data.qpos[:7] = traj_q[t]
                mujoco.mj_forward(mj_model, mj_data)
                renderer.update_scene(mj_data, camera="wrist_cam")
                cached_img = renderer.render().copy()
            elif renderer is None:
                cached_img = np.zeros((64, 64, 3), dtype=np.uint8)
            img_list.append(cached_img)

    obs_arr = np.array(obs_list, dtype=np.float32)
    img_arr = np.array(img_list, dtype=np.uint8)  # (N, 64, 64, 3)
    act_arr = np.array(act_list, dtype=np.float32)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez_compressed(out_path, obs=obs_arr, images=img_arr, actions=act_arr)
        print(f"Saved {len(obs_arr)} RGB+State+Goal samples (obs=17, img=64x64x3) to {out_path}")
    return obs_arr, img_arr, act_arr


def main():
    out = "/mnt/c/Users/droni/Desktop/robot/src/diff_moveit_policy/checkpoints/demos.npz"
    generate_demonstrations(out_path=out)


if __name__ == '__main__':
    main()
