#!/usr/bin/env python3
"""
Native Windows MuJoCo 3D Interactive Viewer for Diff-MoveIt.
Receives real-time joint positions q[0..6] and dynamic obstacle position [x,y,z]
over UDP (port 19500) from WSL2 mujoco_sim_node and renders natively on Windows GPU.
"""

import socket
import struct
import time
import numpy as np
import mujoco
import mujoco.viewer

MODEL_PATH = r"C:\Users\droni\Desktop\robot\src\diff_moveit_mujoco\models\franka_panda_workcell.xml"
UDP_PORT = 19500


def main():
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)

    home_q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], dtype=np.float64)
    data.qpos[:7] = home_q
    mujoco.mj_forward(model, data)

    obs_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dynamic_obstacle")
    obs_mocap_id = model.body_mocapid[obs_body_id] if obs_body_id >= 0 else -1
    peg_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "peg_freejoint")
    peg_qpos_adr = model.jnt_qposadr[peg_jnt_id] if peg_jnt_id >= 0 else -1

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.setblocking(False)

    print(f"[Windows MuJoCo Viewer] Listening on UDP :{UDP_PORT} | Model: {MODEL_PATH}")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -22.0
        viewer.cam.distance = 1.9
        viewer.cam.lookat[:] = [0.35, 0.0, 0.58]

        while viewer.is_running():
            latest_pkt = None
            while True:
                try:
                    pkt, _ = sock.recvfrom(256)
                    if len(pkt) in (80, 152):
                        latest_pkt = pkt
                except BlockingIOError:
                    break

            if latest_pkt is not None:
                if len(latest_pkt) == 152:
                    vals = struct.unpack("19d", latest_pkt)
                    data.qpos[:7] = vals[:7]
                    if len(data.qpos) >= 9:
                        data.qpos[7:9] = vals[7:9]
                    if obs_mocap_id >= 0:
                        data.mocap_pos[obs_mocap_id] = vals[9:12]
                    if peg_qpos_adr >= 0:
                        data.qpos[peg_qpos_adr:peg_qpos_adr + 7] = vals[12:19]
                else:
                    vals = struct.unpack("10d", latest_pkt)
                    data.qpos[:7] = vals[:7]
                    if obs_mocap_id >= 0:
                        data.mocap_pos[obs_mocap_id] = vals[7:10]
                mujoco.mj_forward(model, data)

            viewer.sync()
            time.sleep(0.008)  # ~125 FPS smooth native render


if __name__ == "__main__":
    main()
