#!/bin/bash
killall -9 rviz2 robot_state_publisher ros2 diffusion_server trajectory_manifold_viz safety_filter_node mujoco_sim_node 2>/dev/null
pkill -f "[w]eb_3d_visualizer" 2>/dev/null
pkill -f "[d]ynamic_obstacle_node" 2>/dev/null
sleep 1

source /opt/ros/humble/setup.bash
source /mnt/c/Users/droni/Desktop/robot/install/setup.bash

ros2 launch diff_moveit_mujoco mujoco_system.launch.py gui:=false use_rviz:=false > /tmp/bench_launch.log 2>&1 &
LPID=$!
for i in $(seq 1 15); do
  if ros2 topic list 2>/dev/null | grep -q "/diff_moveit/barrier_telemetry"; then
    break
  fi
  sleep 1
done
pkill -f "[d]ynamic_obstacle_node" 2>/dev/null

python3 /mnt/c/Users/droni/Desktop/robot/src/diff_moveit_bringup/scripts/benchmark_runner.py --trials 50 --duration 0.6 --output /mnt/c/Users/droni/Desktop/robot/diff_moveit_benchmark_results.csv

kill -9 $LPID 2>/dev/null
killall -9 mujoco_sim_node safety_filter_node diffusion_server trajectory_manifold_viz robot_state_publisher 2>/dev/null
pkill -f "[w]eb_3d_visualizer" 2>/dev/null

echo "--- REAL BENCHMARK SUMMARY ---"
python3 -c "
import csv, collections
with open('/mnt/c/Users/droni/Desktop/robot/diff_moveit_benchmark_results.csv') as f:
    rows = list(csv.DictReader(f))
by_m = collections.defaultdict(list)
for r in rows:
    by_m[r['method']].append(r)
for m, rs in by_m.items():
    n = len(rs)
    succ = sum(int(x['success']) for x in rs) / n * 100
    coll = sum(int(x['collision']) for x in rs) / n * 100
    mind = min(float(x['min_clearance_m']) for x in rs)
    maxqp = max(float(x['max_solve_time_ms']) for x in rs)
    print(f'{m:<20} | N={n:2d} | Success={succ:5.1f}% | Collision={coll:5.1f}% | MinDist={mind:+.4f}m | MaxQP={maxqp:.4f}ms')
"
