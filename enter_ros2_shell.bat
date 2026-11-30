@echo off
echo ======================================================================
echo  Diff-MoveIt: Entering Interactive ROS 2 Humble Environment in WSL
echo ======================================================================

wsl -d Ubuntu-22.04 --cd /mnt/c/Users/droni/Desktop/robot bash --rcfile <(echo "source /opt/ros/humble/setup.bash; source /mnt/c/Users/droni/Desktop/robot/install/setup.bash; echo 'ROS 2 Humble + Diff-MoveIt Environment Ready!'")
