@echo off
echo ======================================================================
echo  Diff-MoveIt: Launching RViz 2 Manifold Visualizer
echo ======================================================================

wsl -d Ubuntu-22.04 bash -c "export DISPLAY=:0 && export WAYLAND_DISPLAY=wayland-0 && export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir && export QT_QPA_PLATFORM=xcb && source /opt/ros/humble/setup.bash && source /mnt/c/Users/droni/Desktop/robot/install/setup.bash && ros2 launch diff_moveit_viz view_manifold.launch.py"
pause
