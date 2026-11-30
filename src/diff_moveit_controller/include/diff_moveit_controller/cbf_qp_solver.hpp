#pragma once

#include <Eigen/Dense>
#include <vector>
#include <string>
#include <chrono>

namespace diff_moveit_controller
{

struct ObstacleConstraint
{
  std::string link_name;
  double distance;             // Signed/unsigned distance d_i to obstacle (m)
  Eigen::Vector3d normal;       // Unit normal pointing away from obstacle
  Eigen::Matrix<double, 3, 7> jacobian; // Geometric Jacobian at witness point
  Eigen::Vector3d obstacle_velocity; // Velocity of dynamic obstacle (m/s)
};

struct QPSolution
{
  Eigen::Matrix<double, 7, 1> u_star; // Optimal safe joint velocity (rad/s)
  Eigen::VectorXd delta_slack;        // Slack variables
  bool is_optimal;
  double solve_time_ms;
  double min_barrier_value;
};

class CBFQPSolver
{
public:
  CBFQPSolver();
  ~CBFQPSolver() = default;

  void configure(
    double gamma,
    double d_safe,
    double lambda_slack,
    const Eigen::Matrix<double, 7, 1>& vel_limits,
    const Eigen::Matrix<double, 7, 1>& acc_limits,
    double dt
  );

  QPSolution solve(
    const Eigen::Matrix<double, 7, 1>& q_current,
    const Eigen::Matrix<double, 7, 1>& q_dot_current,
    const Eigen::Matrix<double, 7, 1>& u_nominal,
    const std::vector<ObstacleConstraint>& constraints
  );

private:
  double gamma_{10.0};
  double d_safe_{0.05};
  double lambda_slack_{1000.0};
  double dt_{0.002}; // 500 Hz

  Eigen::Matrix<double, 7, 1> vel_limits_;
  Eigen::Matrix<double, 7, 1> acc_limits_;
  Eigen::Matrix<double, 7, 7> W_; // State weighting matrix
};

} // namespace diff_moveit_controller
