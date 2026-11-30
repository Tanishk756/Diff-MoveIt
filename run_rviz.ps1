param(
    [switch]$HardwareGL
)

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Diff-MoveIt: Launching Standalone RViz 2 Window" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan

# Kill any stale rviz2 process first
wsl -d Ubuntu-22.04 bash -i -c "killall -9 rviz2 2>/dev/null; sleep 0.5"

$envSetup = "unset WAYLAND_DISPLAY; export DISPLAY=:0; export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir; export QT_QPA_PLATFORM=xcb; source /opt/ros/humble/setup.bash; source /mnt/c/Users/droni/Desktop/robot/install/setup.bash"

if ($HardwareGL) {
    Write-Host "[INFO] Starting RViz 2 with Hardware OpenGL (WSLg XCB)..." -ForegroundColor Yellow
    wsl -d Ubuntu-22.04 bash -i -c "$envSetup; rviz2 -d /mnt/c/Users/droni/Desktop/robot/install/diff_moveit_viz/share/diff_moveit_viz/config/diff_moveit_default.rviz"
} else {
    Write-Host "[INFO] Starting RViz 2 in Safe WSLg X11 Rendering Mode (Mesa llvmpipe)..." -ForegroundColor Yellow
    wsl -d Ubuntu-22.04 bash -i -c "$envSetup; export LIBGL_ALWAYS_SOFTWARE=1; rviz2 -d /mnt/c/Users/droni/Desktop/robot/install/diff_moveit_viz/share/diff_moveit_viz/config/diff_moveit_default.rviz"
}
