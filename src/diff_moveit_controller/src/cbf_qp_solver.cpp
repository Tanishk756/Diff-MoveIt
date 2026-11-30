#include "diff_moveit_controller/cbf_qp_solver.hpp"
#include <algorithm>
#include <iostream>

namespace diff_moveit_controller
{

CBFQPSolver::CBFQPSolver()
{
  W_ = Eigen::Matrix<double, 7, 7>::Identity();
  vel_limits_ = Eigen::Matrix<double, 7, 1>::Constant(2.175);
  acc_limits_ = Eigen::Matrix<double, 7, 1>::Constant(15.0);
}

void CBFQPSolver::configure(
  double gamma,
  double d_safe,
  double lambda_slack,
  const Eigen::Matrix<double, 7, 1>& vel_limits,
  const Eigen::Matrix<double, 7, 1>& acc_limits,
  double dt)
{
  gamma_ = gamma;
  d_safe_ = d_safe;
  lambda_slack_ = lambda_slack;
  vel_limits_ = vel_limits;
  acc_limits_ = acc_limits;
  dt_ = dt;
}

QPSolution CBFQPSolver::solve(
  const Eigen::Matrix<double, 7, 1>& q_current,
  const Eigen::Matrix<double, 7, 1>& q_dot_current,
  const Eigen::Matrix<double, 7, 1>& u_nominal,
  const std::vector<ObstacleConstraint>& constraints)
{
  auto start_time = std::chrono::high_resolution_clock::now();
  QPSolution sol;
  sol.u_star = u_nominal;
  sol.is_optimal = true;
  sol.min_barrier_value = 100.0;

  // Franka Panda mechanical joint position limits (with 0.05 rad safety buffer)
  static constexpr double Q_MIN[7] = {-2.84, -1.71, -2.84, -3.02, -2.84,  0.03, -2.84};
  static constexpr double Q_MAX[7] = { 2.84,  1.71,  2.84, -0.12,  2.84,  3.70,  2.84};
  constexpr double gamma_q = 8.0;

  // Compute effective velocity bounds taking acceleration AND joint position CBF limits into account
  Eigen::Matrix<double, 7, 1> u_min;
  Eigen::Matrix<double, 7, 1> u_max;
  for (int i = 0; i < 7; ++i)
  {
    double lower_from_acc = q_dot_current[i] - acc_limits_[i] * dt_;
    double upper_from_acc = q_dot_current[i] + acc_limits_[i] * dt_;
    double lower_from_pos = gamma_q * (Q_MIN[i] - q_current[i]);
    double upper_from_pos = gamma_q * (Q_MAX[i] - q_current[i]);
    u_min[i] = std::max({-vel_limits_[i], lower_from_acc, lower_from_pos});
    u_max[i] = std::min({ vel_limits_[i], upper_from_acc, upper_from_pos});
    if (u_min[i] > u_max[i])
    {
      double mid = 0.5 * (u_min[i] + u_max[i]);
      u_min[i] = mid;
      u_max[i] = mid;
    }
  }

  const size_t M = constraints.size();
  sol.delta_slack = Eigen::VectorXd::Zero(M);

  if (M == 0)
  {
    // No obstacles in scene, clamp nominal to dynamic limits
    for (int i = 0; i < 7; ++i)
    {
      sol.u_star[i] = std::clamp(u_nominal[i], u_min[i], u_max[i]);
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    sol.solve_time_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    return sol;
  }

  // Construct CBF matrix A_cbf and vector b_cbf
  // Condition: n_i^T * J_i * u >= -gamma * (d_i - d_safe) + n_i^T * v_obs - delta_i
  // In standard form: A_cbf * u + delta >= b_cbf
  Eigen::MatrixXd A_cbf(M, 7);
  Eigen::VectorXd b_cbf(M);

  for (size_t i = 0; i < M; ++i)
  {
    const auto& c = constraints[i];
    double h_i = c.distance - d_safe_;
    sol.min_barrier_value = std::min(sol.min_barrier_value, h_i);

    // Gradient: J^T * normal
    Eigen::Matrix<double, 1, 7> grad_h = c.normal.transpose() * c.jacobian;
    A_cbf.row(i) = grad_h;

    // Boundary value
    double time_deriv_compensation = c.normal.dot(c.obstacle_velocity);
    b_cbf[i] = -gamma_ * h_i + time_deriv_compensation;
  }

  // ADMM-based Real-time QP Solver
  // Minimize: 0.5 * (u - u_nom)^T * W * (u - u_nom) + 0.5 * lambda * ||delta||^2
  // s.t. A_cbf * u + delta >= b_cbf
  //      u_min <= u <= u_max
  //      delta >= 0

  Eigen::Matrix<double, 7, 1> u = u_nominal;
  // Initialize to box limits
  for (int i = 0; i < 7; ++i)
  {
    u[i] = std::clamp(u[i], u_min[i], u_max[i]);
  }
  Eigen::VectorXd delta = Eigen::VectorXd::Zero(M);
  Eigen::VectorXd s_ineq = (A_cbf * u - b_cbf).cwiseMax(0.0); // Inequality slack s >= 0 for A*u + delta - s = b
  Eigen::VectorXd lambda_cbf = Eigen::VectorXd::Zero(M); // Dual variables
  double rho = 500.0; // High-stiffness ADMM penalty for small-norm link Jacobians

  const int max_iters = 60;
  for (int iter = 0; iter < max_iters; ++iter)
  {
    // Step 1: Update u
    Eigen::Matrix<double, 7, 7> H_u = W_ + rho * (A_cbf.transpose() * A_cbf);
    Eigen::Matrix<double, 7, 1> g_u = W_ * u_nominal + A_cbf.transpose() * (lambda_cbf + rho * (b_cbf - delta + s_ineq));
    u = H_u.ldlt().solve(g_u);

    // Project u to box constraints
    for (int i = 0; i < 7; ++i)
    {
      u[i] = std::clamp(u[i], u_min[i], u_max[i]);
    }

    // Step 2: Update inequality slack s >= 0 and soft-CBF slack delta >= 0
    Eigen::VectorXd Au = A_cbf * u;
    for (size_t i = 0; i < M; ++i)
    {
      s_ineq[i] = std::max(0.0, (Au[i] + delta[i] - b_cbf[i]) - lambda_cbf[i] / rho);
      double residual_i = b_cbf[i] + s_ineq[i] - Au[i];
      double raw_delta = (rho * residual_i + lambda_cbf[i]) / (lambda_slack_ + rho);
      delta[i] = std::max(0.0, raw_delta);
    }

    // Step 3: Dual update
    Eigen::VectorXd constraint_violation = b_cbf - (Au + delta);
    lambda_cbf = (lambda_cbf + rho * constraint_violation).cwiseMax(0.0);

    // Check convergence
    if (constraint_violation.cwiseMax(0.0).maxCoeff() < 1e-4)
    {
      break;
    }
  }

  sol.u_star = u;
  sol.delta_slack = delta;

  auto end_time = std::chrono::high_resolution_clock::now();
  sol.solve_time_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
  return sol;
}

} // namespace diff_moveit_controller
