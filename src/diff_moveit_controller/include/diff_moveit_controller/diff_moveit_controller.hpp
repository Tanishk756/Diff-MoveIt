#pragma once

#include <memory>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/node_interfaces/lifecycle_node_interface.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "realtime_tools/realtime_buffer.hpp"
#include "realtime_tools/realtime_publisher.hpp"

#include "diff_moveit_msgs/msg/trajectory_chunk.hpp"
#include "diff_moveit_msgs/msg/barrier_telemetry.hpp"
#include "diff_moveit_msgs/msg/dynamic_obstacle_state.hpp"
#include "diff_moveit_msgs/srv/toggle_safety_filter.hpp"
#include "moveit_msgs/msg/planning_scene.hpp"
#include "diff_moveit_controller/cbf_qp_solver.hpp"
#include "diff_moveit_controller/moveit_distance_engine.hpp"
#include "diff_moveit_controller/trajectory_interpolator.hpp"

namespace diff_moveit_controller
{

class DiffMoveItController : public controller_interface::ControllerInterface
{
public:
  DiffMoveItController();
  ~DiffMoveItController() override = default;

  controller_interface::CallbackReturn on_init() override;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;

  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  // Joint configuration
  std::vector<std::string> joint_names_;
  std::vector<std::string> link_names_;
  size_t num_joints_{7};

  // Trajectory Chunk subscriber & smooth interpolator
  rclcpp::Subscription<diff_moveit_msgs::msg::TrajectoryChunk>::SharedPtr chunk_sub_;
  realtime_tools::RealtimeBuffer<std::shared_ptr<diff_moveit_msgs::msg::TrajectoryChunk>> rt_chunk_buffer_;
  TrajectoryInterpolator interpolator_;

  // Dynamic Obstacle & MoveIt 2 PlanningScene subscribers (lock-free 500 Hz updates)
  rclcpp::Subscription<diff_moveit_msgs::msg::DynamicObstacleState>::SharedPtr obstacle_sub_;
  realtime_tools::RealtimeBuffer<std::shared_ptr<diff_moveit_msgs::msg::DynamicObstacleState>> rt_obstacle_buffer_;
  rclcpp::Subscription<moveit_msgs::msg::PlanningScene>::SharedPtr scene_sub_;
  realtime_tools::RealtimeBuffer<std::vector<SceneSphereObstacle>> rt_scene_buffer_;

  // Telemetry Realtime Publisher (Foxglove / RViz)
  std::shared_ptr<rclcpp::Publisher<diff_moveit_msgs::msg::BarrierTelemetry>> telemetry_pub_;
  std::unique_ptr<realtime_tools::RealtimePublisher<diff_moveit_msgs::msg::BarrierTelemetry>> rt_telemetry_pub_;

  // Toggle Service
  rclcpp::Service<diff_moveit_msgs::srv::ToggleSafetyFilter>::SharedPtr toggle_srv_;
  bool safety_filter_enabled_{true};

  // CBF-QP Solver
  CBFQPSolver qp_solver_;
  double gamma_{10.0};
  double d_safe_{0.05};
  double lambda_slack_{1000.0};

  // Current joint state vectors
  Eigen::Matrix<double, 7, 1> q_current_;
  Eigen::Matrix<double, 7, 1> q_dot_current_;
  Eigen::Matrix<double, 7, 1> u_nominal_;

  // Live obstacle constraints populated at 500 Hz via analytical FK/Jacobians
  std::vector<ObstacleConstraint> active_constraints_;
};

} // namespace diff_moveit_controller
