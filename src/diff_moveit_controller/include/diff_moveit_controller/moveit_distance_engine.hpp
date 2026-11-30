#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "moveit_msgs/msg/planning_scene.hpp"
#include "shape_msgs/msg/solid_primitive.hpp"

namespace diff_moveit_controller
{

enum class PrimitiveKind { SPHERE, BOX, CYLINDER };

struct SceneCollisionPrimitive
{
  std::string id;
  PrimitiveKind kind;
  Eigen::Vector3d center;
  Eigen::Vector3d dims; // SPHERE: [r,0,0]; BOX: [hx,hy,hz]; CYLINDER: [r,hz,0]
};

/**
 * @brief Extracts exact SolidPrimitive shapes from MoveIt 2 /planning_scene CollisionObjects
 * and computes exact analytical closest-point surface distances & normals for Spheres, Boxes, and Cylinders.
 */
class MoveItDistanceEngine
{
public:
  static std::vector<SceneCollisionPrimitive> extractFromPlanningScene(
    const moveit_msgs::msg::PlanningScene::SharedPtr& scene)
  {
    std::vector<SceneCollisionPrimitive> primitives;
    if (!scene) return primitives;

    for (const auto& obj : scene->world.collision_objects)
    {
      if (obj.operation == moveit_msgs::msg::CollisionObject::REMOVE) continue;
      for (size_t i = 0; i < obj.primitives.size() && i < obj.primitive_poses.size(); ++i)
      {
        const auto& prim = obj.primitives[i];
        const auto& pose = obj.primitive_poses[i];
        Eigen::Vector3d c(pose.position.x, pose.position.y, pose.position.z);
        if (obj.header.frame_id == "world" || obj.header.frame_id.empty())
        {
          c.z() -= 0.4; // Transform world -> panda_link0
        }

        if (prim.type == shape_msgs::msg::SolidPrimitive::SPHERE && !prim.dimensions.empty())
        {
          primitives.push_back({obj.id, PrimitiveKind::SPHERE, c, Eigen::Vector3d(prim.dimensions[0], 0.0, 0.0)});
        }
        else if (prim.type == shape_msgs::msg::SolidPrimitive::BOX && prim.dimensions.size() >= 3)
        {
          primitives.push_back({obj.id, PrimitiveKind::BOX, c,
            Eigen::Vector3d(0.5 * prim.dimensions[0], 0.5 * prim.dimensions[1], 0.5 * prim.dimensions[2])});
        }
        else if (prim.type == shape_msgs::msg::SolidPrimitive::CYLINDER && prim.dimensions.size() >= 2)
        {
          primitives.push_back({obj.id, PrimitiveKind::CYLINDER, c,
            Eigen::Vector3d(prim.dimensions[1], 0.5 * prim.dimensions[0], 0.0)});
        }
      }
    }
    return primitives;
  }

  static void closestPointDistanceAndNormal(
    const Eigen::Vector3d& p_link,
    double link_radius,
    const SceneCollisionPrimitive& prim,
    double& out_surface_dist,
    Eigen::Vector3d& out_normal)
  {
    if (prim.kind == PrimitiveKind::SPHERE)
    {
      Eigen::Vector3d diff = p_link - prim.center;
      double d = diff.norm();
      out_normal = (d > 1e-5) ? (diff / d) : Eigen::Vector3d(0.0, 0.0, 1.0);
      out_surface_dist = d - (link_radius + prim.dims.x());
    }
    else if (prim.kind == PrimitiveKind::BOX)
    {
      Eigen::Vector3d rel = p_link - prim.center;
      Eigen::Vector3d clamped(
        std::clamp(rel.x(), -prim.dims.x(), prim.dims.x()),
        std::clamp(rel.y(), -prim.dims.y(), prim.dims.y()),
        std::clamp(rel.z(), -prim.dims.z(), prim.dims.z()));
      Eigen::Vector3d diff = rel - clamped;
      double d = diff.norm();
      out_normal = (d > 1e-5) ? (diff / d) : Eigen::Vector3d(0.0, 0.0, 1.0);
      out_surface_dist = d - link_radius;
    }
    else // CYLINDER (Z-aligned)
    {
      Eigen::Vector3d rel = p_link - prim.center;
      double r_xy = std::hypot(rel.x(), rel.y());
      double r_cyl = prim.dims.x();
      double hz = prim.dims.y();
      double cx = (r_xy > r_cyl && r_xy > 1e-6) ? (rel.x() * r_cyl / r_xy) : rel.x();
      double cy = (r_xy > r_cyl && r_xy > 1e-6) ? (rel.y() * r_cyl / r_xy) : rel.y();
      double cz = std::clamp(rel.z(), -hz, hz);
      Eigen::Vector3d diff = rel - Eigen::Vector3d(cx, cy, cz);
      double d = diff.norm();
      out_normal = (d > 1e-5) ? (diff / d) : Eigen::Vector3d(0.0, 0.0, 1.0);
      out_surface_dist = d - link_radius;
    }
  }
};

using SceneSphereObstacle = SceneCollisionPrimitive;

} // namespace diff_moveit_controller
