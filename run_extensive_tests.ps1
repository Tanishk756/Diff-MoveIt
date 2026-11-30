Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Diff-MoveIt: Running Comprehensive Production & Research Test Suite" -ForegroundColor Green
Write-Host " [URDF + PyTorch Policy + 500Hz QP-CBF + ROS 2 Interfaces + Colcon Build]" -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan

wsl -d Ubuntu-22.04 bash -i -c "python3 /mnt/c/Users/droni/Desktop/robot/tests/run_all_tests.py"
