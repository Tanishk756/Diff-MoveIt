#!/bin/bash
echo "========================================================================"
echo " Diff-MoveIt: Live Recording of Actual Gazebo & RViz GUI Windows"
echo "========================================================================"

# Clean up any stale processes
killall -9 Xvfb ign gz gazebo rviz2 move_group robot_state_publisher spawner ros2 fluxbox parameter_bridge diffusion_server 2>/dev/null
rm -f /tmp/.X99-lock /tmp/.X11-unix/X99
sleep 1

# 1. Start Xvfb Virtual Desktop on TCP port 99 (1920x1080x24 with Hardware OpenGL)
Xvfb :99 -listen tcp -nolisten unix -screen 0 1920x1080x24 +extension GLX +render &
X_PID=$!
sleep 1.5

export DISPLAY=127.0.0.1:99.0
export QT_QPA_PLATFORM=xcb

# 2. Start Window Manager to handle window sizing and decoration
fluxbox &
WM_PID=$!
sleep 1

source /opt/ros/humble/setup.bash
source /mnt/c/Users/droni/Desktop/robot/install/setup.bash

echo "[INFO] Launching Full System (Gazebo GUI + RViz 2 GUI + Controllers)..."
ros2 launch diff_moveit_bringup full_system.launch.py gazebo_gui:=true use_rviz:=true &
SYS_PID=$!

echo "[INFO] Waiting 10 seconds for Gazebo, Franka Panda robot spawn, and RViz 2 to map..."
sleep 10

# 3. Position Windows Side-by-Side
# Gazebo on Left half (0, 0, 960, 1080)
# RViz on Right half (960, 0, 960, 1080)
W_GZ=$(xdotool search --onlyvisible --class "ign" 2>/dev/null | head -n 1)
if [ -n "$W_GZ" ]; then
    xdotool windowsize $W_GZ 960 1080
    xdotool windowmove $W_GZ 0 0
    echo "[INFO] Gazebo window positioned on left pane."
fi

W_RV=$(xdotool search --onlyvisible --class "rviz2" 2>/dev/null | head -n 1)
if [ -n "$W_RV" ]; then
    xdotool windowsize $W_RV 960 1080
    xdotool windowmove $W_RV 960 0
    echo "[INFO] RViz2 window positioned on right pane."
fi

# Fallback: if class search didn't catch, use wmctrl
wmctrl -r "rviz2" -e 0,960,0,960,1080 2>/dev/null
wmctrl -r "Gazebo" -e 0,0,0,960,1080 2>/dev/null

# 4. Start streaming live joint motion commands in background
python3 /mnt/c/Users/droni/Desktop/robot/scripts/send_demo_motion.py &
MOTION_PID=$!

# 5. Capture Live High-Resolution Screen PNG
sleep 2
ffmpeg -y -f x11grab -video_size 1920x1080 -i 127.0.0.1:99.0 -vframes 1 /mnt/c/Users/droni/Desktop/robot/evidence/real_gazebo_and_rviz_screen.png

# 6. Record 15 seconds of real live video from the active X11 screen
RECORD_OUT="/mnt/c/Users/droni/Desktop/robot/evidence/real_gazebo_and_rviz_live_recording.mp4"
echo "[INFO] Recording live Gazebo & RViz working on screen for 15 seconds..."
ffmpeg -y -f x11grab -draw_mouse 0 -video_size 1920x1080 -framerate 25 -i 127.0.0.1:99.0 -t 15 -c:v libx264 -preset fast -pix_fmt yuv420p "$RECORD_OUT"

echo "[SUCCESS] Real Gazebo & RViz video recorded to: $RECORD_OUT"

# Clean up
kill -9 $MOTION_PID $SYS_PID $WM_PID $X_PID 2>/dev/null
killall -9 ign gz gazebo rviz2 move_group robot_state_publisher spawner ros2 parameter_bridge diffusion_server 2>/dev/null
echo "[INFO] All processes terminated."
