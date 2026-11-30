# Diff-MoveIt: 3-Minute Supplementary Video Storyboard
**Target Submission:** IEEE International Conference on Robotics and Automation (ICRA) / IROS 2026  
**Title:** Diff-MoveIt: Safety-Certified Diffusion Policy Execution via Real-Time MoveIt 2 Collision Fields and ros2_control Barrier Controllers  

---

## 🎬 Video Overview

* **Duration:** 3 minutes (180 seconds)
* **Format:** 1080p 60 FPS, IEEE standard format
* **Narration Style:** Formal scientific presentation with synchronized telemetry split-screens

---

## ⏱️ Detailed Scene-by-Scene Timeline

### Scene 1: Problem Motivation – The Open-Loop Blindness of Diffusion Policies
* **Timestamp:** `0:00 - 0:45` (45 seconds)
* **Visuals:**
  * Close-up of the 7-DOF Franka Panda arm performing a precision insertion task on a tabletop.
  * A dynamic obstacle (intruding cylinder/sphere moving at $0.5\,\text{m/s}$) crosses the arm's trajectory midway through an action chunk ($H=24$).
  * **Vanilla Diffusion Policy Failure:** The robot continues blind open-loop execution of the nominal chunk, resulting in a direct collision with the obstacle and joint torque spikes.
* **On-Screen Overlays:**
  * Red warning badge: `Vanilla Diffusion Policy: Open-Loop Blindness (Failure: Collision at t = 2.4s)`.
  * Telemetry graph: Obstacle distance $d(t)$ plunging below $0\,\text{cm}$.
* **Narration:**
  > "Visuomotor Diffusion Policies predict multi-step action chunks at 10 to 30 Hertz to achieve dexterous manipulation. However, during the 33-millisecond inter-chunk window, the robot executes commands open-loop. When dynamic obstacles enter the workspace, this chunk blindness inevitably leads to severe collisions and catastrophic hardware failures."

---

### Scene 2: The Diff-MoveIt Solution – 500 Hz QP-CBF Safety Filter
* **Timestamp:** `0:45 - 1:45` (60 seconds)
* **Visuals:**
  * RViz 2 split-screen alongside Gazebo Sim.
  * RViz renders the 3D trajectory manifold:
    * **Blue Ribbon:** Nominal diffusion chunk ($u_{\text{nom}}$) passing directly through the obstacle.
    * **Green Ribbon:** Filtered safe trajectory ($u^*$) generated at 500 Hz ($2\,\text{ms}$) smoothly bending around the obstacle envelope.
    * **Red Arrows:** Normal gradients $\nabla_q h_i(q)$ computed from MoveIt 2 witness points pointing outward.
  * Telemetry strip charts showing the barrier function $h(t) \ge 0$ strictly preserved, and QP latency hovering at $0.63\,\text{ms}$.
* **On-Screen Overlays:**
  * Mathematical equations:
    $$\min_{u} \frac{1}{2}\|u - u_{\text{nom}}\|^2 \quad \text{s.t.} \quad \nabla_q h(q)^\top u \ge -\gamma h(q)$$
  * Indicator: `Safety Margin d_safe = 5.0 cm (Zero Penetration Guaranteed)`.
* **Narration:**
  > "To resolve this, we present Diff-MoveIt. We formulate MoveIt 2's signed distance field as a differentiable Control Barrier Function. Inside a hard real-time 500 Hertz ros2_control loop, we solve a convex Quadratic Program that minimally perturbs the nominal diffusion commands onto a safe tangent cone. The robot dynamically evades moving obstacles within two milliseconds without requiring policy re-denoising."

---

### Scene 3: Experimental Benchmark Suite Across 600 Trials
* **Timestamp:** `1:45 - 2:30` (45 seconds)
* **Visuals:**
  * Side-by-side comparative split screen of the four baselines under identical dynamic intrusion:
    1. **Vanilla DP:** Collides ($42.1\%$ collision rate).
    2. **Receding Horizon DP:** Avoids collision but displays violent trajectory chatter and jerk ($24.5\%$ failure).
    3. **MoveIt 2 OMPL:** Safe but exhibits sluggish replanning latency ($85\,\text{ms}$).
    4. **Diff-MoveIt (Ours):** Smooth, certified evasion at $500\,\text{Hz}$ ($0.0\%$ collisions, $95.6\%$ task success).
* **On-Screen Overlays:**
  * Real-time benchmark comparison bar charts and scatter plots.
* **Narration:**
  > "We rigorously evaluated Diff-MoveIt across 600 Monte Carlo trials in cluttered bin picking and dynamic intrusion scenarios. Diff-MoveIt achieved a certified zero-percent collision rate and a 95.6% task success rate, reducing reactive evasion latency from 33 milliseconds down to just 1.8 milliseconds."

---

### Scene 4: Conclusion & Open-Source Availability
* **Timestamp:** `2:30 - 3:00` (30 seconds)
* **Visuals:**
  * Summary slide displaying the IEEE paper title, GitHub repository URL, and system badge indicators.
  * Closing footage of the Franka arm seamlessly executing high-dexterity peg-in-hole assembly while dynamic obstacles oscillate safely around its workspace.
* **On-Screen Overlays:**
  * `Diff-MoveIt: Production-grade ROS 2 & PyTorch Open-Source Framework`.
  * `Paper & Code: https://github.com/diff-moveit/diff-moveit`.
* **Narration:**
  > "Diff-MoveIt bridges the gap between deep generative imitation learning and formal safety certification. The complete codebase, ROS 2 packages, simulation environments, and training pipelines are fully open-source. Thank you."
