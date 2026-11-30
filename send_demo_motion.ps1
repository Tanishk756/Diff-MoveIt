Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Diff-MoveIt: Sending Real-Time Motion Commands (500Hz CBF Tracking)" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan

wsl -d Ubuntu-22.04 bash -i -c "python3 /mnt/c/Users/droni/Desktop/robot/scripts/send_demo_motion.py"
