param(
    [switch]$HardwareGL
)

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Diff-MoveIt: Launching Full System in WSL2 (Ubuntu 22.04)" -ForegroundColor Green
Write-Host " [Gazebo 3D Sim + Franka Panda + MoveIt 2 + Diffusion + 3D WebGL]" -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan

wsl -d Ubuntu-22.04 bash -i -c "killall -9 ign gz gazebo ruby rviz2 move_group robot_state_publisher spawner ros2 parameter_bridge diffusion_server trajectory_manifold_viz 2>/dev/null; pkill -f web_3d_visualizer 2>/dev/null; sleep 1"

Start-Job -ScriptBlock { Start-Sleep -Seconds 9; Start-Process "http://localhost:8090" } | Out-Null
Write-Host "[INFO] Live 3D WebGL Visualizer will open at: http://localhost:8090" -ForegroundColor Green

$envSetup = "unset WAYLAND_DISPLAY; export DISPLAY=:0; export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir; export PULSE_SERVER=/mnt/wslg/PulseServer; export QT_QPA_PLATFORM=xcb; export IGN_GAZEBO_RESOURCE_PATH=/opt/ros/humble/share:/mnt/c/Users/droni/Desktop/robot/install/diff_moveit_description/share; export GZ_SIM_RESOURCE_PATH=/opt/ros/humble/share:/mnt/c/Users/droni/Desktop/robot/install/diff_moveit_description/share; export IGN_GAZEBO_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib; export GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib; source /opt/ros/humble/setup.bash; source /mnt/c/Users/droni/Desktop/robot/install/setup.bash"

if ($HardwareGL) {
    wsl -d Ubuntu-22.04 bash -i -c "$envSetup; ros2 launch diff_moveit_bringup full_system.launch.py"
} else {
    wsl -d Ubuntu-22.04 bash -i -c "$envSetup; export LIBGL_ALWAYS_SOFTWARE=1; ros2 launch diff_moveit_bringup full_system.launch.py"
}
