#!/bin/bash
echo "========================================================================"
echo " Diff-MoveIt: Recording Real Showcase Demo (Gazebo GUI + RViz 2 GUI)"
echo "========================================================================"

# Kill any stale instances
killall -9 Xvfb ign gz gazebo rviz2 move_group robot_state_publisher spawner ros2 fluxbox parameter_bridge diffusion_server 2>/dev/null
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
sleep 1

# 1. Start Xvfb (Hardware OpenGL enabled via Mesa D3D12/RTX 2060)
Xvfb :99 -listen tcp -nolisten unix -screen 0 1920x1080x24 +extension GLX +render &
XPID=$!
sleep 1.5

export DISPLAY=127.0.0.1:99.0
export QT_QPA_PLATFORM=xcb
export IGN_GAZEBO_RESOURCE_PATH=/opt/ros/humble/share:/mnt/c/Users/droni/Desktop/robot/install/diff_moveit_description/share
export GZ_SIM_RESOURCE_PATH=/opt/ros/humble/share:/mnt/c/Users/droni/Desktop/robot/install/diff_moveit_description/share
export IGN_GAZEBO_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib
export GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib

# 2. Start Fluxbox window manager & sleek background
fluxbox &
FLUX_PID=$!
sleep 0.5
xsetroot -solid "#0F172A"

source /opt/ros/humble/setup.bash
source /mnt/c/Users/droni/Desktop/robot/install/setup.bash

echo "[INFO] Launching Full System (Ignition Gazebo GUI + RViz 2 GUI + 500 Hz QP Controller)..."
ros2 launch diff_moveit_bringup full_system.launch.py gazebo_gui:=true use_rviz:=true &
LAUNCH_PID=$!

echo "[INFO] Waiting 12 seconds for Gazebo simulation, physics engine, robot mesh spawning, and RViz 2..."
sleep 12

echo "[INFO] Current mapped X11 windows:"
wmctrl -l -G -p -x

# 3. Position Gazebo GUI on Left Half (0, 0, 960, 1080)
wmctrl -x -r "ign-gazebo-gui.Gazebo GUI" -e 0,0,0,960,1080 2>/dev/null
wmctrl -r "Gazebo" -e 0,0,0,960,1080 2>/dev/null

# 4. Position RViz 2 on Right Half (960, 0, 960, 1080)
wmctrl -x -r "rviz2.rviz2" -e 0,960,0,960,1080 2>/dev/null
wmctrl -r "rviz2" -e 0,960,0,960,1080 2>/dev/null

sleep 2

# 5. Start real-time closed-loop motion streaming (30 Hz diffusion trajectory chunks)
python3 /mnt/c/Users/droni/Desktop/robot/scripts/send_demo_motion.py &
MOTION_PID=$!

sleep 1

# 6. Capture high-resolution desktop snapshot
ffmpeg -y -f x11grab -video_size 1920x1080 -i 127.0.0.1:99.0 -vframes 1 /mnt/c/Users/droni/Desktop/robot/evidence/showcase_gazebo_and_rviz_desktop.png

# 7. Record 20 seconds of real-time dual-window screen video
OUT_MP4="/mnt/c/Users/droni/Desktop/robot/evidence/diff_moveit_real_gazebo_rviz_showcase.mp4"
echo "[INFO] Recording live Gazebo & RViz working on screen for 20 seconds..."
ffmpeg -y -f x11grab -draw_mouse 0 -video_size 1920x1080 -framerate 25 -i 127.0.0.1:99.0 -t 20 -c:v libx264 -preset fast -pix_fmt yuv420p "$OUT_MP4"

echo "[SUCCESS] Real showcase video recorded to: $OUT_MP4"

# Clean up
kill -9 $MOTION_PID $LAUNCH_PID $FLUX_PID $XPID 2>/dev/null
killall -9 ign gz gazebo rviz2 move_group robot_state_publisher spawner ros2 parameter_bridge diffusion_server 2>/dev/null
echo "[INFO] Cleaned up all background simulation processes."
