#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"
#include "diff_moveit_msgs/msg/trajectory_chunk.hpp"
#include "diff_moveit_msgs/msg/barrier_telemetry.hpp"
#include "diff_moveit_msgs/msg/dynamic_obstacle_state.hpp"
#include "diff_moveit_msgs/srv/toggle_safety_filter.hpp"
#include "moveit_msgs/msg/planning_scene.hpp"

#include "diff_moveit_controller/cbf_qp_solver.hpp"
#include "diff_moveit_controller/obstacle_constraints.hpp"
#include "diff_moveit_controller/trajectory_interpolator.hpp"

namespace diff_moveit_controller
{

/**
 * @brief Simulator-agnostic 500 Hz QP-CBF Safety Filter Node.
 * Runs the exact same C++ CBFQPSolver, PandaKinematics, and TrajectoryInterpolator
 * for simulators outside ros2_control (e.g., MuJoCo, Isaac Sim, or real hardware topics).
 */
class SafetyFilterNode : public rclcpp::Node
{
public:
  SafetyFilterNode()
  : Node("diff_moveit_safety_filter")
  {
    declare_parameter<double>("barrier_gain_gamma", 6.0);
    declare_parameter<double>("safety_margin_d_safe", 0.05);
    declare_parameter<double>("slack_penalty_lambda", 100000.0);
    declare_parameter<double>("control_rate_hz", 500.0);

    gamma_ = get_parameter("barrier_gain_gamma").as_double();
    d_safe_ = get_parameter("safety_margin_d_safe").as_double();
    lambda_slack_ = get_parameter("slack_penalty_lambda").as_double();
    double rate_hz = get_parameter("control_rate_hz").as_double();
    double dt = 1.0 / std::max(50.0, rate_hz);

    Eigen::Matrix<double, 7, 1> vel_limits;
    vel_limits << 2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61;
    Eigen::Matrix<double, 7, 1> acc_limits;
    acc_limits << 15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0;
    qp_solver_.configure(gamma_, d_safe_, lambda_slack_, vel_limits, acc_limits, dt);

    q_current_.setZero();
    q_dot_current_.setZero();
    u_prev_.setZero();

    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", 10,
      [this](const sensor_msgs::msg::JointState::SharedPtr msg)
      {
        if (msg->position.size() >= 7)
        {
          for (int i = 0; i < 7; ++i)
          {
            q_current_[i] = msg->position[i];
            if (msg->velocity.size() >= 7)
            {
              q_dot_current_[i] = msg->velocity[i];
            }
          }
          has_joint_state_ = true;
        }
      });

    chunk_sub_ = create_subscription<diff_moveit_msgs::msg::TrajectoryChunk>(
      "/diff_moveit/trajectory_chunk", 10,
      [this](const diff_moveit_msgs::msg::TrajectoryChunk::SharedPtr msg)
      {
        interpolator_.updateChunk(msg, now().seconds());
      });

    obstacle_sub_ = create_subscription<diff_moveit_msgs::msg::DynamicObstacleState>(
      "/diff_moveit/dynamic_obstacle", 10,
      [this](const diff_moveit_msgs::msg::DynamicObstacleState::SharedPtr msg)
      {
        latest_obstacle_ = msg;
      });

    scene_sub_ = create_subscription<moveit_msgs::msg::PlanningScene>(
      "/planning_scene", 10,
      [this](const moveit_msgs::msg::PlanningScene::SharedPtr msg)
      {
        scene_obstacles_ = MoveItDistanceEngine::extractFromPlanningScene(msg);
      });

    cmd_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
      "/diff_moveit/safe_joint_velocities", 10);

    telemetry_pub_ = create_publisher<diff_moveit_msgs::msg::BarrierTelemetry>(
      "/diff_moveit/barrier_telemetry", 10);

    toggle_srv_ = create_service<diff_moveit_msgs::srv::ToggleSafetyFilter>(
      "/diff_moveit/toggle_safety_filter",
      [this](
        const std::shared_ptr<diff_moveit_msgs::srv::ToggleSafetyFilter::Request> req,
        std::shared_ptr<diff_moveit_msgs::srv::ToggleSafetyFilter::Response> res)
      {
        safety_filter_enabled_ = req->enable_barrier_filter;
        if (req->barrier_gain_gamma > 0.0) gamma_ = req->barrier_gain_gamma;
        if (req->safety_margin_d_safe > 0.0) d_safe_ = req->safety_margin_d_safe;
        Eigen::Matrix<double, 7, 1> v_lim, a_lim;
        v_lim << 2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61;
        a_lim << 15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0;
        qp_solver_.configure(gamma_, d_safe_, lambda_slack_, v_lim, a_lim, 0.002);
        res->success = true;
        res->message = safety_filter_enabled_ ? "MoveIt-CBF Filter ENABLED" : "MoveIt-CBF Filter DISABLED";
      });

    auto period_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(dt));
    timer_ = create_wall_timer(period_ns, std::bind(&SafetyFilterNode::controlStep, this));

    RCLCPP_INFO(get_logger(), "Simulator-Agnostic QP-CBF Safety Filter Node running at %.0f Hz.", rate_hz);
  }

private:
  void controlStep()
  {
    if (!has_joint_state_) return;

    double now_sec = now().seconds();
    Eigen::Matrix<double, 7, 1> u_nom = interpolator_.sampleVelocity(now_sec);
    auto c_res = buildObstacleConstraints(q_current_, latest_obstacle_, scene_obstacles_);

    QPSolution sol;
    if (safety_filter_enabled_)
    {
      sol = qp_solver_.solve(q_current_, u_prev_, u_nom, c_res.constraints);
    }
    else
    {
      sol.u_star = u_nom;
      sol.is_optimal = true;
      sol.solve_time_ms = 0.01;
      sol.min_barrier_value = c_res.closest_distance - d_safe_;
    }
    u_prev_ = sol.u_star;

    std_msgs::msg::Float64MultiArray cmd_msg;
    cmd_msg.data.resize(7);
    for (int i = 0; i < 7; ++i) cmd_msg.data[i] = sol.u_star[i];
    cmd_pub_->publish(cmd_msg);

    diff_moveit_msgs::msg::BarrierTelemetry tel;
    tel.header.stamp = now();
    tel.header.frame_id = "panda_link0";
    tel.critical_link_name = c_res.critical_link;
    tel.barrier_value = sol.min_barrier_value;
    tel.safety_margin = d_safe_;
    tel.qp_optimal = sol.is_optimal;
    tel.solve_time_ms = sol.solve_time_ms;
    tel.velocity_perturbation_norm = (sol.u_star - u_nom).norm();
    tel.nominal_velocities.resize(7);
    tel.certified_velocities.resize(7);
    for (int i = 0; i < 7; ++i)
    {
      tel.nominal_velocities[i] = u_nom[i];
      tel.certified_velocities[i] = sol.u_star[i];
    }
    telemetry_pub_->publish(tel);
  }

  CBFQPSolver qp_solver_;
  TrajectoryInterpolator interpolator_;
  double gamma_{10.0};
  double d_safe_{0.05};
  double lambda_slack_{1000.0};
  bool safety_filter_enabled_{true};
  bool has_joint_state_{false};

  Eigen::Matrix<double, 7, 1> q_current_;
  Eigen::Matrix<double, 7, 1> q_dot_current_;
  Eigen::Matrix<double, 7, 1> u_prev_;
  std::shared_ptr<diff_moveit_msgs::msg::DynamicObstacleState> latest_obstacle_;
  std::vector<SceneSphereObstacle> scene_obstacles_;

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<diff_moveit_msgs::msg::TrajectoryChunk>::SharedPtr chunk_sub_;
  rclcpp::Subscription<diff_moveit_msgs::msg::DynamicObstacleState>::SharedPtr obstacle_sub_;
  rclcpp::Subscription<moveit_msgs::msg::PlanningScene>::SharedPtr scene_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pub_;
  rclcpp::Publisher<diff_moveit_msgs::msg::BarrierTelemetry>::SharedPtr telemetry_pub_;
  rclcpp::Service<diff_moveit_msgs::srv::ToggleSafetyFilter>::SharedPtr toggle_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

} // namespace diff_moveit_controller

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<diff_moveit_controller::SafetyFilterNode>());
  rclcpp::shutdown();
  return 0;
}
