#include <cmath>
#include <cstdio>
#include <vector>
#include <Eigen/Dense>
#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <diff_moveit_msgs/msg/trajectory_chunk.hpp>
#include <diff_moveit_msgs/msg/barrier_telemetry.hpp>
#include <diff_moveit_msgs/msg/dynamic_obstacle_state.hpp>

namespace
{
Eigen::Matrix4d rotZ(double t)
{
  double c = std::cos(t), s = std::sin(t);
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T(0, 0) = c; T(0, 1) = -s; T(1, 0) = s; T(1, 1) = c;
  return T;
}
Eigen::Matrix4d rotX(double a)
{
  double c = std::cos(a), s = std::sin(a);
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T(1, 1) = c; T(1, 2) = -s; T(2, 1) = s; T(2, 2) = c;
  return T;
}
Eigen::Matrix4d trans(double x, double y, double z)
{
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T(0, 3) = x; T(1, 3) = y; T(2, 3) = z;
  return T;
}

Eigen::Vector3d computePandaTCP(const std::vector<double>& q)
{
  constexpr double PI_2 = 1.5707963267948966;
  constexpr double PI_4 = 0.7853981633974483;
  if (q.size() < 7) return Eigen::Vector3d(0.5, 0.0, 0.4);
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T = T * trans(0.0, 0.0, 0.333) * rotZ(q[0]);
  T = T * rotX(-PI_2) * rotZ(q[1]);
  T = T * trans(0.0, -0.316, 0.0) * rotX(PI_2) * rotZ(q[2]);
  T = T * trans(0.0825, 0.0, 0.0) * rotX(PI_2) * rotZ(q[3]);
  T = T * trans(-0.0825, 0.384, 0.0) * rotX(-PI_2) * rotZ(q[4]);
  T = T * rotX(PI_2) * rotZ(q[5]);
  T = T * trans(0.088, 0.0, 0.0) * rotX(PI_2) * rotZ(q[6]);
  T = T * trans(0.0, 0.0, 0.107) * rotZ(-PI_4);
  T = T * trans(0.0, 0.0, 0.1034);
  return T.block<3, 1>(0, 3);
}
} // namespace

class TrajectoryManifoldViz : public rclcpp::Node
{
public:
  TrajectoryManifoldViz()
  : Node("trajectory_manifold_viz")
  {
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
      "/diff_moveit/viz/markers", 10);

    chunk_sub_ = create_subscription<diff_moveit_msgs::msg::TrajectoryChunk>(
      "/diff_moveit/trajectory_chunk", 10,
      std::bind(&TrajectoryManifoldViz::on_chunk, this, std::placeholders::_1));

    telemetry_sub_ = create_subscription<diff_moveit_msgs::msg::BarrierTelemetry>(
      "/diff_moveit/barrier_telemetry", 10,
      std::bind(&TrajectoryManifoldViz::on_telemetry, this, std::placeholders::_1));

    obstacle_sub_ = create_subscription<diff_moveit_msgs::msg::DynamicObstacleState>(
      "/diff_moveit/dynamic_obstacle", 10,
      std::bind(&TrajectoryManifoldViz::on_obstacle, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(), "Trajectory Manifold Visualizer initialized (Real FK + Live Obstacle).");
  }

private:
  void on_chunk(const diff_moveit_msgs::msg::TrajectoryChunk::SharedPtr msg)
  {
    visualization_msgs::msg::MarkerArray markers;

    // Nominal Trajectory Line Strip (Blue) computed via real Franka FK
    visualization_msgs::msg::Marker line_strip;
    line_strip.header = msg->header;
    line_strip.header.frame_id = "panda_link0";
    line_strip.ns = "nominal_trajectory";
    line_strip.id = 0;
    line_strip.type = visualization_msgs::msg::Marker::LINE_STRIP;
    line_strip.action = visualization_msgs::msg::Marker::ADD;
    line_strip.scale.x = 0.015;
    line_strip.color.r = 0.1f;
    line_strip.color.g = 0.6f;
    line_strip.color.b = 1.0f;
    line_strip.color.a = 0.9f;

    for (const auto& wp : msg->waypoints)
    {
      if (wp.positions.size() >= 7)
      {
        Eigen::Vector3d p_tcp = computePandaTCP(wp.positions);
        geometry_msgs::msg::Point p;
        p.x = p_tcp.x();
        p.y = p_tcp.y();
        p.z = p_tcp.z();
        line_strip.points.push_back(p);
      }
    }

    if (!line_strip.points.empty())
    {
      markers.markers.push_back(line_strip);
      marker_pub_->publish(markers);
    }
  }

  void on_obstacle(const diff_moveit_msgs::msg::DynamicObstacleState::SharedPtr msg)
  {
    visualization_msgs::msg::MarkerArray markers;
    double pz_link0 = msg->pose.position.z;
    if (msg->header.frame_id == "world" || msg->header.frame_id.empty())
    {
      pz_link0 -= 0.4;
    }

    // Core Obstacle Sphere (Red)
    visualization_msgs::msg::Marker obs_sphere;
    obs_sphere.header = msg->header;
    obs_sphere.header.frame_id = "panda_link0";
    obs_sphere.ns = "dynamic_obstacle";
    obs_sphere.id = 2;
    obs_sphere.type = visualization_msgs::msg::Marker::SPHERE;
    obs_sphere.action = visualization_msgs::msg::Marker::ADD;
    obs_sphere.pose.position.x = msg->pose.position.x;
    obs_sphere.pose.position.y = msg->pose.position.y;
    obs_sphere.pose.position.z = pz_link0;
    obs_sphere.pose.orientation.w = 1.0;
    double d = msg->radius * 2.0;
    obs_sphere.scale.x = d;
    obs_sphere.scale.y = d;
    obs_sphere.scale.z = d;
    obs_sphere.color.r = 0.95f;
    obs_sphere.color.g = 0.15f;
    obs_sphere.color.b = 0.15f;
    obs_sphere.color.a = 0.95f;

    // Translucent Safety Margin Envelope (Yellow/Amber)
    visualization_msgs::msg::Marker safety_halo = obs_sphere;
    safety_halo.ns = "obstacle_safety_halo";
    safety_halo.id = 3;
    double d_safe = (msg->radius + 0.05) * 2.0;
    safety_halo.scale.x = d_safe;
    safety_halo.scale.y = d_safe;
    safety_halo.scale.z = d_safe;
    safety_halo.color.r = 1.0f;
    safety_halo.color.g = 0.75f;
    safety_halo.color.b = 0.05f;
    safety_halo.color.a = 0.25f;

    markers.markers.push_back(obs_sphere);
    markers.markers.push_back(safety_halo);
    marker_pub_->publish(markers);
  }

  void on_telemetry(const diff_moveit_msgs::msg::BarrierTelemetry::SharedPtr msg)
  {
    visualization_msgs::msg::MarkerArray markers;

    visualization_msgs::msg::Marker text_marker;
    text_marker.header = msg->header;
    text_marker.header.frame_id = "panda_link0";
    text_marker.ns = "barrier_text";
    text_marker.id = 1;
    text_marker.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    text_marker.action = visualization_msgs::msg::Marker::ADD;
    text_marker.pose.position.x = 0.45;
    text_marker.pose.position.y = 0.0;
    text_marker.pose.position.z = 0.85;
    text_marker.scale.z = 0.055;

    char buf[160];
    std::snprintf(buf, sizeof(buf), "h(q): %.3f m (%s) | QP: %.3f ms | ||du||: %.2f",
      msg->barrier_value, msg->critical_link_name.c_str(), msg->solve_time_ms, msg->velocity_perturbation_norm);
    text_marker.text = buf;

    if (msg->barrier_value > 0.05)
    {
      text_marker.color.r = 0.2f; text_marker.color.g = 0.9f; text_marker.color.b = 0.2f;
    }
    else if (msg->barrier_value > 0.0)
    {
      text_marker.color.r = 1.0f; text_marker.color.g = 0.7f; text_marker.color.b = 0.1f;
    }
    else
    {
      text_marker.color.r = 0.95f; text_marker.color.g = 0.15f; text_marker.color.b = 0.15f;
    }
    text_marker.color.a = 1.0f;

    markers.markers.push_back(text_marker);
    marker_pub_->publish(markers);
  }

  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Subscription<diff_moveit_msgs::msg::TrajectoryChunk>::SharedPtr chunk_sub_;
  rclcpp::Subscription<diff_moveit_msgs::msg::BarrierTelemetry>::SharedPtr telemetry_sub_;
  rclcpp::Subscription<diff_moveit_msgs::msg::DynamicObstacleState>::SharedPtr obstacle_sub_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<TrajectoryManifoldViz>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
