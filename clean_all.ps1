Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Diff-MoveIt: Terminating all ROS 2, Gazebo, and RViz processes..." -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan

wsl -d Ubuntu-22.04 bash -i -c "killall -9 ign gz gazebo ruby rviz2 move_group robot_state_publisher spawner ros2 parameter_bridge diffusion_server trajectory_manifold_viz 2>/dev/null; sleep 1"

Write-Host "[SUCCESS] All background processes terminated and cleared." -ForegroundColor Green
