# Ground truth state of dynamic obstacles in Gazebo for evaluation
std_msgs/Header header

string obstacle_id
geometry_msgs/Pose pose
geometry_msgs/Twist velocity
float64 radius                         # Collision sphere/bounding radius (meters)
bool is_intruding                      # True if inside robot workspace boundary
