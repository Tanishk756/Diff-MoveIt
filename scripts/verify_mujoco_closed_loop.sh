#!/bin/bash
source /opt/ros/humble/setup.bash
source /mnt/c/Users/droni/Desktop/robot/install/setup.bash
rm -f /tmp/mujoco_test_bench.csv
ros2 launch diff_moveit_mujoco mujoco_system.launch.py gui:=false use_rviz:=false > /tmp/mujoco_launch.log 2>&1 &
LPID=$!
sleep 4
python3 /mnt/c/Users/droni/Desktop/robot/src/diff_moveit_bringup/scripts/benchmark_runner.py --trials 2 --duration 2.0 --output /tmp/mujoco_test_bench.csv
kill -9 $LPID 2>/dev/null
killall -9 mujoco_sim_node safety_filter_node diffusion_server trajectory_manifold_viz robot_state_publisher 2>/dev/null
echo "--- MUJOCO BENCHMARK CSV ---"
cat /tmp/mujoco_test_bench.csv
echo "--- MUJOCO LAUNCH LOG (TAIL) ---"
tail -n 20 /tmp/mujoco_launch.log
