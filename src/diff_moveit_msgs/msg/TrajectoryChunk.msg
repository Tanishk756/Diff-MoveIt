# Trajectory Chunk published by the Diffusion Policy Engine (~30 Hz)
std_msgs/Header header

uint32 chunk_id            # Monotonically increasing chunk identifier
uint32 horizon             # Number of waypoints in chunk (e.g., H=24)
float64 dt                 # Time delta between waypoints (e.g., 0.0333s for 30 Hz or 0.05s)

Waypoint[] waypoints       # Array of length H containing planned future states
float64 confidence_score   # Policy confidence score or negative diffusion loss
bool is_receding_horizon   # True if generated in continuous receding horizon mode
