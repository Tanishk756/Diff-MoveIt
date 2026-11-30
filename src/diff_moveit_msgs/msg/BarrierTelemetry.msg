# Real-Time Barrier Function Telemetry from ros2_control loop (500 Hz)
std_msgs/Header header

# Safety barrier evaluation
float64 min_distance                   # Minimum distance from robot to any obstacle (meters)
string critical_link_name              # Name of the robot link closest to collision
float64 barrier_value                  # h(q) = d_min - d_safe
float64 safety_margin                  # Parameter d_safe (meters)

# QP Solver status
bool qp_optimal                        # True if QP found optimal safe solution
float64 solve_time_ms                  # Time taken to solve QP (milliseconds)
float64[] slack_variables              # Non-negative slack delta to prevent infeasibility
float64 velocity_perturbation_norm     # || u* - u_nom || (deviation from diffusion intention)

# Safe output command
float64[] nominal_velocities           # u_nom (from trajectory chunk)
float64[] certified_velocities         # u* (safe velocity output to hardware)
float64[] joint_torques                # Actual / estimated joint efforts (Nm)
