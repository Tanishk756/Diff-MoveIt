param(
    [switch]$LinuxGUI
)

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Diff-MoveIt: Launching Full System in MuJoCo + Live 3D Visualizer" -ForegroundColor Green
Write-Host " [MuJoCo 500 Hz Physics + C++ QP-CBF + PyTorch Diffusion + 3D WebGL]" -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan

wsl -d Ubuntu-22.04 bash -i -c "killall -9 rviz2 robot_state_publisher ros2 diffusion_server trajectory_manifold_viz safety_filter_node mujoco_sim_node 2>/dev/null; pkill -f web_3d_visualizer 2>/dev/null; sleep 1"

# Open guaranteed hardware-accelerated 3D WebGL Visualizer in default Windows browser
Start-Job -ScriptBlock { Start-Sleep -Seconds 4; Start-Process "http://localhost:8090" } | Out-Null
Write-Host "[INFO] Opening Live 3D Visualizer at: http://localhost:8090" -ForegroundColor Green

$envSetup = "unset WAYLAND_DISPLAY; export DISPLAY=:0; export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir; export QT_QPA_PLATFORM=xcb; export LIBGL_ALWAYS_SOFTWARE=1; source /opt/ros/humble/setup.bash; source /mnt/c/Users/droni/Desktop/robot/install/setup.bash"

if ($LinuxGUI) {
    Write-Host "[INFO] Also launching native Linux MuJoCo + RViz 2 WSLg windows..." -ForegroundColor Yellow
    wsl -d Ubuntu-22.04 bash -i -c "$envSetup; ros2 launch diff_moveit_mujoco mujoco_system.launch.py gui:=true use_rviz:=true"
} else {
    Write-Host "[INFO] Running MuJoCo 500 Hz Physics + 3D WebGL UI (use -LinuxGUI to also spawn WSLg windows)." -ForegroundColor Cyan
    wsl -d Ubuntu-22.04 bash -i -c "$envSetup; ros2 launch diff_moveit_mujoco mujoco_system.launch.py gui:=false use_rviz:=false"
}
