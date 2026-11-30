@echo off
echo ======================================================================
echo  Diff-MoveIt: Running Automated 600-Trial Monte Carlo Benchmark
echo  [Logging results to diff_moveit_benchmark_results.csv]
echo ======================================================================

wsl -d Ubuntu-22.04 bash -c "source /opt/ros/humble/setup.bash && source /mnt/c/Users/droni/Desktop/robot/install/setup.bash && python3 /mnt/c/Users/droni/Desktop/robot/src/diff_moveit_bringup/scripts/benchmark_runner.py"
pause
