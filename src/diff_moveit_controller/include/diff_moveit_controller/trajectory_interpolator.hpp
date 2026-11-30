#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <Eigen/Dense>
#include "diff_moveit_msgs/msg/trajectory_chunk.hpp"

namespace diff_moveit_controller
{

/**
 * @brief Smooth C1/C2 trajectory chunk interpolator for 30 Hz -> 500 Hz bridging.
 * Evaluates cubic Hermite velocity interpolation across all waypoints in a chunk,
 * with smooth exponential decay if a chunk expires without replacement.
 */
class TrajectoryInterpolator
{
public:
  void updateChunk(const std::shared_ptr<diff_moveit_msgs::msg::TrajectoryChunk>& chunk, double now_sec)
  {
    if (!chunk || chunk->waypoints.empty())
    {
      return;
    }
    if (chunk != current_chunk_)
    {
      current_chunk_ = chunk;
      chunk_start_sec_ = now_sec;
    }
  }

  Eigen::Matrix<double, 7, 1> sampleVelocity(double now_sec) const
  {
    Eigen::Matrix<double, 7, 1> u_nom = Eigen::Matrix<double, 7, 1>::Zero();
    if (!current_chunk_ || current_chunk_->waypoints.empty())
    {
      return u_nom;
    }

    const size_t N = current_chunk_->waypoints.size();
    const double dt = (current_chunk_->dt > 1e-4) ? current_chunk_->dt : 0.0333;
    const double elapsed = std::max(0.0, now_sec - chunk_start_sec_);
    const double total_duration = static_cast<double>(N - 1) * dt;

    if (N == 1 || elapsed >= total_duration)
    {
      const auto& last_wp = current_chunk_->waypoints.back();
      if (last_wp.velocities.size() == 7)
      {
        // Smooth decay after chunk horizon expires (prevents sudden jerks or runaway)
        double overtime = std::max(0.0, elapsed - total_duration);
        double decay = std::exp(-overtime / 0.15);
        for (int i = 0; i < 7; ++i)
        {
          u_nom[i] = last_wp.velocities[i] * decay;
        }
      }
      return u_nom;
    }

    // Find segment [k, k+1]
    double exact_idx = elapsed / dt;
    size_t k = std::min(N - 2, static_cast<size_t>(std::floor(exact_idx)));
    double tau = std::clamp(exact_idx - static_cast<double>(k), 0.0, 1.0);

    // Smoothstep (C1 Hermite blending) between waypoint k and k+1
    double s = tau * tau * (3.0 - 2.0 * tau);

    const auto& wp0 = current_chunk_->waypoints[k];
    const auto& wp1 = current_chunk_->waypoints[k + 1];
    if (wp0.velocities.size() == 7 && wp1.velocities.size() == 7)
    {
      for (int i = 0; i < 7; ++i)
      {
        u_nom[i] = (1.0 - s) * wp0.velocities[i] + s * wp1.velocities[i];
      }
    }
    return u_nom;
  }

private:
  std::shared_ptr<diff_moveit_msgs::msg::TrajectoryChunk> current_chunk_;
  double chunk_start_sec_{0.0};
};

} // namespace diff_moveit_controller
