# Single waypoint in a robot trajectory chunk
builtin_interfaces/Duration time_from_start
float64[] positions       # Joint angles in radians (e.g., 7 for Franka Panda)
float64[] velocities      # Joint velocities in rad/s
float64[] accelerations   # Joint accelerations in rad/s^2
float64[] efforts         # Joint torques in Nm
geometry_msgs/Pose ee_pose # Corresponding Cartesian End-Effector pose
