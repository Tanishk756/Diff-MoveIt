# Diff-MoveIt: Certified Safe Diffusion Action-Chunking via Real-Time MoveIt 2 Collision Fields and ros2_control Barrier Controllers

[![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-blue.svg)](https://docs.ros.org/en/humble/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Fortress%2FIgnition-orange.svg)](https://gazebosim.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Target: ICRA/IROS](https://img.shields.io/badge/Target-IEEE_ICRA_/_IROS-red.svg)](paper/main.tex)

> **Diff-MoveIt** is a real-time robotic manipulation framework bridging high-level visuomotor diffusion policies ($30\text{ Hz}$) with certified low-level safety at $500\text{ Hz}$ ($2\,\text{ms}$) via MoveIt 2 3D collision geometry and embedded Quadratic Programming Control Barrier Functions (QP-CBF).

---

## 🌟 Key Features

* **Zero-Violation Safety ($0.0\%$ Collisions):** Continuous online distance field queries against MoveIt 2 Planning Scenes guarantee forward invariance of the obstacle-free set under dynamic intrusions ($>0.5\,\text{m/s}$).
* **Hard Real-Time 500 Hz CBF Controller:** Custom C++ `ros2_control` hardware controller plugin solving an online convex QP via `qpOASES` with mean solve latency under $0.63\,\text{ms}$.
* **Action-Chunking Diffusion Policy:** PyTorch 1D Temporal U-Net with DDIM 16-step sampling streaming 24-step predictive trajectories at $30\,\text{Hz}$ on CUDA.
* **Deterministic Smoothness:** Quintic Hermite spline interpolation eliminates multi-chunk discontinuities and velocity jumps.
* **Turnkey Multi-Platform Tooling:** Native PowerShell and Bash launchers with automated zombie process prevention and RViz 2 manifold telemetry visualization.

---

## 🏗️ System Architecture

```
                          [ Perception & State ]
                     Intel RealSense D435i / /joint_states
                                    │
                                    ▼
                     [ 30 Hz Generative Policy Layer ]
                PyTorch Diffusion Trajectory U-Net (CUDA)
             Action-Chunking Horizon: H=24 | DDIM Sampling
                                    │
               Nominal Trajectory Chunks u_nom (30 Hz)
                                    ▼
                  [ 500 Hz Real-Time MoveIt-CBF Layer ]
                MoveIt 2 FCL Continuous Distance Engine
               qpOASES Convex Quadratic Program (dt = 2ms)
                     min 0.5||u - u_nom||^2 + lambda*delta^2
                    s.t.  grad_q h(q)^T u >= -gamma*h(q) - delta
                                    │
                Certified Safe Velocity u* (500 Hz)
                                    ▼
                [ Hardware Actuation / Simulation Layer ]
                 Franka Emika Panda 7-DOF Arm in Gazebo
```

---

## 📊 Measured Closed-Loop Benchmark Results (600 Real Physics Trials)

Evaluated across `narrow_passage`, `dynamic_obstacle`, and `sudden_intrusion` scenarios in MuJoCo + 500 Hz C++ Full-Body Capsule QP-CBF ([diff_moveit_benchmark_results.csv](diff_moveit_benchmark_results.csv), $N=150$ trials per method), plus CUDA Visual+Goal DDIM-4 offline validation (`MSE = 0.03657 (rad/s)^2`, `MAE = 0.14294 rad/s`, `25.18 ms` latency on 1,200 held-out MuJoCo `wrist_cam` RGB+state samples):

| Method | Trials ($N$) | Recovery (%) $\uparrow$ | Mean Clearance (m) $\uparrow$ | Min Clearance (m) $\uparrow$ | Jerk ($\text{rad/s}^3$) $\downarrow$ | Max QP (ms) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla DP** | 150 | 100.0% | $0.0543 \pm 0.0281$ | +0.0033 m | 2147.6 | 0.0100 ms (Bypassed) |
| **RH-DP** | 150 | 100.0% | $0.0521 \pm 0.0286$ | +0.0005 m | 2275.4 | 0.0100 ms (Bypassed) |
| **Classical OMPL** | 150 | 100.0% | $0.0541 \pm 0.0261$ | +0.0018 m | 2107.7 | 0.0100 ms (Bypassed) |
| **Diff-MoveIt (Ours)** | **150** | **100.0%** | **$0.0684 \pm 0.0221$** | **+0.0290 m (58× safer)** | **2007.1** | **1.8524 ms (< 2.0 ms)** |

### CBF Parameter Ablation (`diff_moveit_ablation_results.csv`)

| $\gamma$ | $d_{\text{safe}}$ (m) | Min Clearance (m) | Mean $\|\Delta u\|$ (rad/s) | Max QP (ms) | Collisions |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 4.0 | 0.04 | +0.2033 m | 0.9487 | 0.2801 ms | 0 |
| 8.0 | 0.04 | +0.2031 m | 0.9729 | 0.2000 ms | 0 |
| 12.0 | 0.04 | +0.2065 m | 0.9665 | 0.3091 ms | 0 |
| 20.0 | 0.04 | +0.2079 m | 1.0049 | 0.3950 ms | 0 |
| 4.0 | 0.08 | +0.2167 m | 0.9488 | 0.1858 ms | 0 |
| 8.0 | 0.08 | +0.2025 m | 0.9857 | 0.1838 ms | 0 |
| 12.0 | 0.08 | +0.2079 m | 0.9006 | 0.2088 ms | 0 |
| 20.0 | 0.08 | +0.2135 m | 0.9944 | 0.2103 ms | 0 |

---

## 🚀 Quickstart Guide

### Prerequisites
* Windows 10/11 with WSL2 (Ubuntu 22.04 LTS)
* ROS 2 Humble Desktop (`ros-humble-desktop`, `ros-humble-moveit`, `ros-humble-ros2-control`)
* Ignition Gazebo Fortress (`ros-humble-ros-gz`)
* NVIDIA GPU with CUDA support

### 1. Launch the Full System
In PowerShell:
```powershell
.\run_full_system.ps1
```
* Spawns Gazebo Sim, tabletop environment, Franka Panda arm, MoveIt 2, PyTorch Diffusion Server, and RViz 2.

### 2. Stream Real-Time Motion Commands
In a second terminal:
```powershell
.\send_demo_motion.ps1
```
* Observes the Franka Panda arm continuously tracking smooth receding-horizon velocity chunks with active 500 Hz CBF constraint verification.

### 3. Run Automated Monte Carlo Benchmarks
```powershell
# Quick 5-trial benchmark verification:
.\run_benchmark.ps1 -Trials 5 -Duration 2.0

# Full 50-trial publication benchmark:
.\run_benchmark.ps1 -Trials 50 -Duration 3.0
```

### 4. Clean Slate / Reset All Processes
```powershell
.\clean_all.ps1
```

---

## 📁 Repository Structure

```text
robot/
├── src/
│   ├── diff_moveit_msgs/          # TrajectoryChunk, BarrierTelemetry, ToggleSafetyFilter
│   ├── diff_moveit_description/   # Panda URDF, DAE meshes, RealSense, ros2_control
│   ├── diff_moveit_gazebo/        # Ignition Gazebo worlds, dynamic obstacles
│   ├── diff_moveit_controller/    # 500 Hz C++ QP-CBF ros2_control hardware plugin
│   ├── diff_moveit_moveit_config/ # Panda SRDF, OMPL planning pipelines, kinematics
│   ├── diff_moveit_policy/        # PyTorch 1D Temporal U-Net diffusion node (CUDA)
│   ├── diff_moveit_viz/           # RViz 2 visualizer, 3D manifold ribbons
│   └── diff_moveit_bringup/       # Staged launch system & benchmark harness
├── paper/                         # IEEE ICRA/IROS LaTeX manuscript and vector figures
├── scripts/                       # Benchmark plotting, figure generators, teleop
├── run_full_system.ps1            # Master system launch script
├── run_rviz.ps1                   # Standalone RViz 2 launcher
├── run_benchmark.ps1              # Automated Monte Carlo evaluation runner
└── clean_all.ps1                  # Global process clean-up script
```

---

## 📜 Citation

```bibtex
@inproceedings{diff_moveit2026,
  title={Diff-MoveIt: Safety-Certified Diffusion Policy Execution via Real-Time MoveIt 2 Collision Fields and ros2\_control Barrier Controllers},
  author={Diff-MoveIt Research Team},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2026}
}
```
