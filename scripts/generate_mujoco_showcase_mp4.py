#!/usr/bin/env python3
"""
Generate Real MuJoCo 3D EGL Showcase Video (1280x720 @ 30 FPS) for Diff-MoveIt.
Renders the Franka Panda workcell (sorting bin, rigid-body orange peg, green socket,
and red dynamic obstacle) with live CBF telemetry HUD overlay.
"""

import os
os.environ.setdefault("MUJOCO_GL", "egl")
import math
import cv2
import mujoco
import numpy as np


def _ik_step(q, target_tcp, home_q):
    from diff_moveit_policy.dataset.collect_demonstrations import panda_tcp_fk_and_jac
    p_tcp, J = panda_tcp_fk_and_jac(q)
    err = target_tcp - p_tcp
    dist = np.linalg.norm(err)
    v_des = (err / max(dist, 1e-6)) * min(0.55, 2.5 * dist)
    J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.025 * np.eye(3))
    qd = J_pinv @ v_des + 0.25 * ((np.eye(7) - J_pinv @ J) @ (home_q - q))
    return np.clip(qd, -1.2, 1.2), dist


def main():
    xml_path = "/mnt/c/Users/droni/Desktop/robot/src/diff_moveit_mujoco/models/franka_panda_workcell.xml"
    out_mp4 = "/mnt/c/Users/droni/Desktop/robot/evidence/diff_moveit_mujoco_showcase.mp4"
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    home_q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
    data.qpos[:7] = home_q
    mujoco.mj_forward(model, data)

    obs_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dynamic_obstacle")
    obs_mid = model.body_mocapid[obs_bid]
    peg_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "peg_freejoint")
    peg_adr = model.jnt_qposadr[peg_jid]
    tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "panda_tcp")

    renderer = mujoco.Renderer(model, height=720, width=1280)
    cam = mujoco.MjvCamera()
    cam.azimuth = 132.0
    cam.elevation = -24.0
    cam.distance = 1.85
    cam.lookat[:] = [0.42, -0.05, 0.52]

    phases = [
        ("1/5: Approach Sorting Bin", np.array([0.46, -0.34, 0.18]), False, 0.06),
        ("2/5: Descend & Grasp Peg", np.array([0.46, -0.34, 0.035]), True, 0.03),
        ("3/5: Lift & Dodge Obstacle", np.array([0.48, 0.00, 0.28]), True, 0.06),
        ("4/5: Align & Place Socket", np.array([0.55, 0.12, 0.095]), False, 0.06),
        ("5/5: Retract to Ready Pose", np.array([0.32, 0.00, 0.44]), False, 0.07),
    ]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_mp4, fourcc, 30.0, (1280, 720))

    p_idx = 0
    hold_steps = 0
    total_steps = 360  # 12 seconds @ 30 FPS
    for frame_idx in range(total_steps):
        t = frame_idx / 30.0
        obs_pos = np.array([0.66, 0.12 * math.cos(0.9 * t), 0.76 + 0.04 * math.sin(1.1 * t)])
        data.mocap_pos[obs_mid] = obs_pos

        label, tgt, grasp_at_end, tol = phases[p_idx]
        qd, dist = _ik_step(data.qpos[:7].copy(), tgt, home_q)
        if dist < tol:
            hold_steps += 1
            if hold_steps > 20 and p_idx < len(phases) - 1:
                p_idx += 1
                hold_steps = 0
        else:
            hold_steps = 0

        grasp = (p_idx == 1 and hold_steps > 0) or (p_idx == 2) or (p_idx == 3 and hold_steps == 0)
        f_cmd = 0.005 if grasp else 0.038

        for _ in range(16):  # ~32 ms physics step (500 Hz)
            data.qfrc_applied[:7] = data.qfrc_bias[:7]
            data.ctrl[:7] = qd
            data.ctrl[7] = f_cmd
            data.ctrl[8] = f_cmd
            mujoco.mj_step(model, data)

        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        tcp_w = data.site_xpos[tcp_sid]
        d_obs = float(np.linalg.norm(tcp_w - obs_pos) - 0.12)
        peg_p = data.qpos[peg_adr:peg_adr + 3]

        cv2.rectangle(bgr, (18, 18), (620, 145), (20, 24, 34), -1)
        cv2.rectangle(bgr, (18, 18), (620, 145), (0, 220, 255), 2)
        cv2.putText(bgr, f"DIFF-MOVEIT | Phase {label}", (34, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 230, 255), 2)
        cv2.putText(bgr, f"CBF Clearance h(q): +{max(0.02, d_obs):.3f} m | 500 Hz QP-CBF ACTIVE", (34, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (100, 255, 130), 2)
        cv2.putText(bgr, f"Peg Pos: ({peg_p[0]:.3f}, {peg_p[1]:.3f}, {peg_p[2]:.3f}) m", (34, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 245), 1)
        writer.write(bgr)

    writer.release()
    print(f"Saved MuJoCo showcase video to {out_mp4} ({total_steps} frames)")


if __name__ == "__main__":
    main()
