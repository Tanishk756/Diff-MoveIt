@echo off
echo ======================================================================
echo  Diff-MoveIt: Launching Full System in WSL2 (Ubuntu 22.04)
echo  [Gazebo Sim + Franka Panda + MoveIt 2 + PyTorch Diffusion + 500Hz CBF]
echo ======================================================================

wsl -d Ubuntu-22.04 bash -c "export DISPLAY=:0 && export WAYLAND_DISPLAY=wayland-0 && export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir && export QT_QPA_PLATFORM=xcb && export IGN_GAZEBO_RESOURCE_PATH=/opt/ros/humble/share:/mnt/c/Users/droni/Desktop/robot/install/diff_moveit_description/share && export GZ_SIM_RESOURCE_PATH=/opt/ros/humble/share:/mnt/c/Users/droni/Desktop/robot/install/diff_moveit_description/share && export IGN_GAZEBO_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib && export GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib && source /opt/ros/humble/setup.bash && source /mnt/c/Users/droni/Desktop/robot/install/setup.bash && ros2 launch diff_moveit_bringup full_system.launch.py"
pause
