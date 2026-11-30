#pragma once

#include <string>
#include <vector>
#include <Eigen/Dense>
#include "diff_moveit_msgs/msg/dynamic_obstacle_state.hpp"
#include "diff_moveit_controller/cbf_qp_solver.hpp"
#include "diff_moveit_controller/kinematics_helper.hpp"
#include "diff_moveit_controller/moveit_distance_engine.hpp"

namespace diff_moveit_controller
{

struct ConstraintBuildResult
{
  std::vector<ObstacleConstraint> constraints;
  std::string critical_link{"panda_tcp"};
  double closest_distance{100.0};
};

/**
 * @brief Builds real-time 3D CBF ObstacleConstraints from dense full-body Panda FK/Jacobians,
 * the latest DynamicObstacleState, MoveIt 2 PlanningScene objects, and the tabletop workcell plane.
 */
inline ConstraintBuildResult buildObstacleConstraints(
  const Eigen::Matrix<double, 7, 1>& q_current,
  const std::shared_ptr<diff_moveit_msgs::msg::DynamicObstacleState>& obs_msg,
  const std::vector<SceneSphereObstacle>& scene_obstacles = {})
{
  ConstraintBuildResult result;
  const auto links = PandaKinematics::compute(q_current);
  result.constraints.reserve(links.size() * (1 + scene_obstacles.size()) + 6);

  auto add_sphere_obstacle = [&](const Eigen::Vector3d& p_obs, const Eigen::Vector3d& v_obs, double r_obs) {
    for (const auto& link : links)
    {
      Eigen::Vector3d diff = link.position - p_obs;
      double center_dist = diff.norm();
      Eigen::Vector3d normal = (center_dist > 1e-5)
        ? (diff / center_dist)
        : Eigen::Vector3d(0.0, 0.0, 1.0);

      double surface_dist = center_dist - (link.bounding_radius + r_obs);

      ObstacleConstraint c;
      c.link_name = link.name;
      c.distance = surface_dist;
      c.normal = normal;
      c.jacobian = link.jacobian;
      c.obstacle_velocity = v_obs;
      result.constraints.push_back(c);

      if (surface_dist < result.closest_distance)
      {
        result.closest_distance = surface_dist;
        result.critical_link = link.name;
      }
    }
  };

  // 1. Dynamic / Static 3D Obstacle constraints across all 10 full-body capsule points
  if (obs_msg && obs_msg->radius > 0.0)
  {
    Eigen::Vector3d p_obs(
      obs_msg->pose.position.x,
      obs_msg->pose.position.y,
      obs_msg->pose.position.z);
    if (obs_msg->header.frame_id == "world" || obs_msg->header.frame_id.empty())
    {
      p_obs.z() -= 0.4;
    }

    Eigen::Vector3d v_obs(
      obs_msg->velocity.linear.x,
      obs_msg->velocity.linear.y,
      obs_msg->velocity.linear.z);

    add_sphere_obstacle(p_obs, v_obs, obs_msg->radius);
  }

  // 2. MoveIt 2 PlanningScene collision objects (exact Box/Cylinder/Sphere closest-point distance)
  for (const auto& s_obs : scene_obstacles)
  {
    for (const auto& link : links)
    {
      double surface_dist = 0.0;
      Eigen::Vector3d normal;
      MoveItDistanceEngine::closestPointDistanceAndNormal(
        link.position, link.bounding_radius, s_obs, surface_dist, normal);

      ObstacleConstraint c;
      c.link_name = link.name;
      c.distance = surface_dist;
      c.normal = normal;
      c.jacobian = link.jacobian;
      c.obstacle_velocity = Eigen::Vector3d::Zero();
      result.constraints.push_back(c);

      if (surface_dist < result.closest_distance)
      {
        result.closest_distance = surface_dist;
        result.critical_link = link.name;
      }
    }
  }

  // 3. Tabletop surface safety plane constraint (z_table = 0.0 in panda_link0 frame for x > 0.12 m)
  for (size_t idx = 3; idx < links.size(); ++idx)
  {
    const auto& link = links[idx];
    if (link.position.x() > 0.12)
    {
      // Allow panda_tcp to descend to z = 0.04 m (grasp height) while protecting forearm/elbow links
      double eff_radius = (link.name == "panda_tcp") ? -0.02 : link.bounding_radius;
      double table_dist = link.position.z() - eff_radius;
      ObstacleConstraint table_c;
      table_c.link_name = link.name + "_table";
      table_c.distance = table_dist;
      table_c.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
      table_c.jacobian = link.jacobian;
      table_c.obstacle_velocity = Eigen::Vector3d::Zero();
      result.constraints.push_back(table_c);

      if (table_dist < result.closest_distance)
      {
        result.closest_distance = table_dist;
        result.critical_link = link.name;
      }
    }
  }

  return result;
}

} // namespace diff_moveit_controller
