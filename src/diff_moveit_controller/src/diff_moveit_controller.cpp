#include "diff_moveit_controller/diff_moveit_controller.hpp"
#include "diff_moveit_controller/obstacle_constraints.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace diff_moveit_controller
{

DiffMoveItController::DiffMoveItController()
: controller_interface::ControllerInterface()
{
}

controller_interface::CallbackReturn DiffMoveItController::on_init()
{
  try
  {
    auto node = get_node();
    std::vector<std::string> default_joints = {
      "panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
      "panda_joint5", "panda_joint6", "panda_joint7"
    };
    std::vector<std::string> default_links = {
      "panda_link1", "panda_link2", "panda_link3", "panda_link4",
      "panda_link5", "panda_link6", "panda_link7", "panda_hand"
    };

    if (!node->has_parameter("joints")) {
      node->declare_parameter<std::vector<std::string>>("joints", default_joints);
    }
    if (!node->has_parameter("robot_links")) {
      node->declare_parameter<std::vector<std::string>>("robot_links", default_links);
    }
    if (!node->has_parameter("barrier_gain_gamma")) {
      node->declare_parameter<double>("barrier_gain_gamma", 12.0);
    }
    if (!node->has_parameter("safety_margin_d_safe")) {
      node->declare_parameter<double>("safety_margin_d_safe", 0.08);
    }
    if (!node->has_parameter("slack_penalty_lambda")) {
      node->declare_parameter<double>("slack_penalty_lambda", 100000.0);
    }
    if (!node->has_parameter("velocity_limits")) {
      node->declare_parameter<std::vector<double>>("velocity_limits", {2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61});
    }
    if (!node->has_parameter("acceleration_limits")) {
      node->declare_parameter<std::vector<double>>("acceleration_limits", {15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0});
    }
  }
  catch (const std::exception & e)
  {
    RCLCPP_ERROR(get_node()->get_logger(), "Exception during on_init: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration DiffMoveItController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration conf;
  conf.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & joint : joint_names_)
  {
    conf.names.push_back(joint + "/velocity");
  }
  return conf;
}

controller_interface::InterfaceConfiguration DiffMoveItController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration conf;
  conf.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  for (const auto & joint : joint_names_)
  {
    conf.names.push_back(joint + "/position");
    conf.names.push_back(joint + "/velocity");
  }
  return conf;
}

controller_interface::CallbackReturn DiffMoveItController::on_configure(
  const rclcpp_lifecycle::State & /* previous_state */)
{
  auto node = get_node();
  joint_names_ = node->get_parameter("joints").as_string_array();
  if (joint_names_.empty()) {
    joint_names_ = {
      "panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
      "panda_joint5", "panda_joint6", "panda_joint7"
    };
  }
  link_names_ = node->get_parameter("robot_links").as_string_array();
  if (link_names_.empty()) {
    link_names_ = {
      "panda_link1", "panda_link2", "panda_link3", "panda_link4",
      "panda_link5", "panda_link6", "panda_link7", "panda_hand"
    };
  }
  num_joints_ = joint_names_.size();

  if (num_joints_ != 7)
  {
    RCLCPP_ERROR(node->get_logger(), "DiffMoveItController requires exactly 7 joints for Franka Panda, got %zu", num_joints_);
    return controller_interface::CallbackReturn::ERROR;
  }

  gamma_ = node->get_parameter("barrier_gain_gamma").as_double();
  d_safe_ = node->get_parameter("safety_margin_d_safe").as_double();
  lambda_slack_ = node->get_parameter("slack_penalty_lambda").as_double();

  auto v_lim_vec = node->get_parameter("velocity_limits").as_double_array();
  auto a_lim_vec = node->get_parameter("acceleration_limits").as_double_array();

  Eigen::Matrix<double, 7, 1> vel_limits;
  Eigen::Matrix<double, 7, 1> acc_limits;
  for (size_t i = 0; i < 7; ++i)
  {
    vel_limits[i] = v_lim_vec[i];
    acc_limits[i] = a_lim_vec[i];
  }

  qp_solver_.configure(gamma_, d_safe_, lambda_slack_, vel_limits, acc_limits, 0.002);

  // Subscribe to Trajectory Chunks
  chunk_sub_ = node->create_subscription<diff_moveit_msgs::msg::TrajectoryChunk>(
    "/diff_moveit/trajectory_chunk",
    rclcpp::QoS(10),
    [this](const std::shared_ptr<diff_moveit_msgs::msg::TrajectoryChunk> msg)
    {
      rt_chunk_buffer_.writeFromNonRT(msg);
    });

  // Subscribe to Live Dynamic Obstacle State
  obstacle_sub_ = node->create_subscription<diff_moveit_msgs::msg::DynamicObstacleState>(
    "/diff_moveit/dynamic_obstacle",
    rclcpp::QoS(10),
    [this](const std::shared_ptr<diff_moveit_msgs::msg::DynamicObstacleState> msg)
    {
      rt_obstacle_buffer_.writeFromNonRT(msg);
    });

  // Subscribe to MoveIt 2 /planning_scene CollisionObjects
  scene_sub_ = node->create_subscription<moveit_msgs::msg::PlanningScene>(
    "/planning_scene",
    rclcpp::QoS(10),
    [this](const std::shared_ptr<moveit_msgs::msg::PlanningScene> msg)
    {
      rt_scene_buffer_.writeFromNonRT(MoveItDistanceEngine::extractFromPlanningScene(msg));
    });

  // Setup Real-time Telemetry Publisher
  telemetry_pub_ = node->create_publisher<diff_moveit_msgs::msg::BarrierTelemetry>(
    "/diff_moveit/barrier_telemetry", rclcpp::SystemDefaultsQoS());
  rt_telemetry_pub_ = std::make_unique<realtime_tools::RealtimePublisher<diff_moveit_msgs::msg::BarrierTelemetry>>(
    telemetry_pub_);

  // Toggle Service
  toggle_srv_ = node->create_service<diff_moveit_msgs::srv::ToggleSafetyFilter>(
    "/diff_moveit/toggle_safety_filter",
    [this](
      const std::shared_ptr<diff_moveit_msgs::srv::ToggleSafetyFilter::Request> req,
      std::shared_ptr<diff_moveit_msgs::srv::ToggleSafetyFilter::Response> res)
    {
      safety_filter_enabled_ = req->enable_barrier_filter;
      if (req->barrier_gain_gamma > 0.0)
      {
        gamma_ = req->barrier_gain_gamma;
      }
      if (req->safety_margin_d_safe > 0.0)
      {
        d_safe_ = req->safety_margin_d_safe;
      }
      Eigen::Matrix<double, 7, 1> v_lim, a_lim;
      auto v_vec = get_node()->get_parameter("velocity_limits").as_double_array();
      auto a_vec = get_node()->get_parameter("acceleration_limits").as_double_array();
      for (size_t i = 0; i < 7; ++i) { v_lim[i] = v_vec[i]; a_lim[i] = a_vec[i]; }
      qp_solver_.configure(gamma_, d_safe_, lambda_slack_, v_lim, a_lim, 0.002);
      res->success = true;
      res->message = safety_filter_enabled_ ? "MoveIt-CBF Filter ENABLED" : "MoveIt-CBF Filter DISABLED (Ablation Mode)";
      RCLCPP_INFO(get_node()->get_logger(), "%s", res->message.c_str());
    });

  q_current_.setZero();
  q_dot_current_.setZero();
  u_nominal_.setZero();

  RCLCPP_INFO(node->get_logger(), "DiffMoveItController configured successfully at 500 Hz (Live FK-CBF enabled).");
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn DiffMoveItController::on_activate(
  const rclcpp_lifecycle::State & /* previous_state */)
{
  RCLCPP_INFO(get_node()->get_logger(), "DiffMoveItController activated.");
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn DiffMoveItController::on_deactivate(
  const rclcpp_lifecycle::State & /* previous_state */)
{
  for (size_t i = 0; i < num_joints_; ++i)
  {
    command_interfaces_[i].set_value(0.0);
  }
  RCLCPP_INFO(get_node()->get_logger(), "DiffMoveItController deactivated.");
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::return_type DiffMoveItController::update(
  const rclcpp::Time & time, const rclcpp::Duration & /* period */)
{
  // 1. Read joint state feedback (500 Hz)
  for (size_t i = 0; i < num_joints_; ++i)
  {
    q_current_[i] = state_interfaces_[2 * i].get_value();
    q_dot_current_[i] = state_interfaces_[2 * i + 1].get_value();
  }

  // 2. Smoothly interpolate nominal velocity from latest TrajectoryChunk
  double now_sec = time.seconds();
  auto chunk_ptr = *(rt_chunk_buffer_.readFromRT());
  interpolator_.updateChunk(chunk_ptr, now_sec);
  u_nominal_ = interpolator_.sampleVelocity(now_sec);

  // 3. Build live 3D obstacle + MoveIt PlanningScene + tabletop CBF constraints
  auto obs_ptr = *(rt_obstacle_buffer_.readFromRT());
  auto scene_obs = *(rt_scene_buffer_.readFromRT());
  auto c_res = buildObstacleConstraints(q_current_, obs_ptr, scene_obs);
  active_constraints_ = std::move(c_res.constraints);

  // 4. Solve CBF-QP or bypass if ablation mode
  QPSolution sol;
  if (safety_filter_enabled_)
  {
    sol = qp_solver_.solve(q_current_, q_dot_current_, u_nominal_, active_constraints_);
  }
  else
  {
    sol.u_star = u_nominal_;
    sol.is_optimal = true;
    sol.solve_time_ms = 0.01;
    sol.min_barrier_value = c_res.closest_distance - d_safe_;
  }

  // 5. Send safe commands to hardware
  for (size_t i = 0; i < num_joints_; ++i)
  {
    command_interfaces_[i].set_value(sol.u_star[i]);
  }

  // 6. Publish real-time telemetry (non-blocking)
  if (rt_telemetry_pub_ && rt_telemetry_pub_->trylock())
  {
    auto & msg = rt_telemetry_pub_->msg_;
    msg.header.stamp = time;
    msg.header.frame_id = "panda_link0";
    msg.critical_link_name = c_res.critical_link;
    msg.barrier_value = sol.min_barrier_value;
    msg.safety_margin = d_safe_;
    msg.qp_optimal = sol.is_optimal;
    msg.solve_time_ms = sol.solve_time_ms;
    msg.velocity_perturbation_norm = (sol.u_star - u_nominal_).norm();

    msg.nominal_velocities.resize(7);
    msg.certified_velocities.resize(7);
    for (size_t i = 0; i < 7; ++i)
    {
      msg.nominal_velocities[i] = u_nominal_[i];
      msg.certified_velocities[i] = sol.u_star[i];
    }
    rt_telemetry_pub_->unlockAndPublish();
  }

  return controller_interface::return_type::OK;
}

} // namespace diff_moveit_controller

PLUGINLIB_EXPORT_CLASS(
  diff_moveit_controller::DiffMoveItController,
  controller_interface::ControllerInterface
)
