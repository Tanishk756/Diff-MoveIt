#pragma once

#include <array>
#include <cmath>
#include <string>
#include <vector>
#include <Eigen/Dense>

namespace diff_moveit_controller
{

struct LinkKinematics
{
  std::string name;
  Eigen::Vector3d position;
  Eigen::Matrix<double, 3, 7> jacobian;
  double bounding_radius;
};

/**
 * @brief Exact analytical Forward Kinematics & Geometric Jacobians for Franka Emika Panda (7-DOF)
 * with dense full-body capsule sampling along upper arm, elbow, forearm, wrist, and gripper.
 */
class PandaKinematics
{
public:
  static Eigen::Matrix4d rotZ(double theta)
  {
    double c = std::cos(theta);
    double s = std::sin(theta);
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T(0, 0) = c;  T(0, 1) = -s;
    T(1, 0) = s;  T(1, 1) = c;
    return T;
  }

  static Eigen::Matrix4d rotX(double alpha)
  {
    double c = std::cos(alpha);
    double s = std::sin(alpha);
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T(1, 1) = c;  T(1, 2) = -s;
    T(2, 1) = s;  T(2, 2) = c;
    return T;
  }

  static Eigen::Matrix4d trans(double x, double y, double z)
  {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T(0, 3) = x;
    T(1, 3) = y;
    T(2, 3) = z;
    return T;
  }

  static std::vector<LinkKinematics> compute(const Eigen::Matrix<double, 7, 1>& q)
  {
    constexpr double PI_2 = 1.5707963267948966;
    constexpr double PI_4 = 0.7853981633974483;

    std::array<Eigen::Vector3d, 7> joint_p;
    std::array<Eigen::Vector3d, 7> joint_z;

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();

    // Joint 1
    T = T * trans(0.0, 0.0, 0.333);
    joint_p[0] = T.block<3, 1>(0, 3);
    joint_z[0] = T.block<3, 1>(0, 2);
    T = T * rotZ(q[0]);

    // Joint 2
    T = T * rotX(-PI_2);
    joint_p[1] = T.block<3, 1>(0, 3);
    joint_z[1] = T.block<3, 1>(0, 2);
    T = T * rotZ(q[1]);
    Eigen::Vector3d p_link2_mid = (T * trans(0.0, -0.158, 0.0)).block<3, 1>(0, 3);

    // Joint 3
    T = T * trans(0.0, -0.316, 0.0) * rotX(PI_2);
    joint_p[2] = T.block<3, 1>(0, 3);
    joint_z[2] = T.block<3, 1>(0, 2);
    T = T * rotZ(q[2]);
    Eigen::Vector3d p_link3 = T.block<3, 1>(0, 3);

    // Joint 4 (Elbow)
    T = T * trans(0.0825, 0.0, 0.0) * rotX(PI_2);
    joint_p[3] = T.block<3, 1>(0, 3);
    joint_z[3] = T.block<3, 1>(0, 2);
    T = T * rotZ(q[3]);
    Eigen::Vector3d p_link4 = T.block<3, 1>(0, 3);
    // Dense forearm capsule samples along link4 -> link5 (0.384 m span)
    Eigen::Vector3d p_link4_low = (T * trans(-0.0275, 0.128, 0.0)).block<3, 1>(0, 3);
    Eigen::Vector3d p_link4_mid = (T * trans(-0.0550, 0.256, 0.0)).block<3, 1>(0, 3);

    // Joint 5 (Wrist)
    T = T * trans(-0.0825, 0.384, 0.0) * rotX(-PI_2);
    joint_p[4] = T.block<3, 1>(0, 3);
    joint_z[4] = T.block<3, 1>(0, 2);
    T = T * rotZ(q[4]);
    Eigen::Vector3d p_link5 = T.block<3, 1>(0, 3);

    // Joint 6
    T = T * rotX(PI_2);
    joint_p[5] = T.block<3, 1>(0, 3);
    joint_z[5] = T.block<3, 1>(0, 2);
    T = T * rotZ(q[5]);
    Eigen::Vector3d p_link6 = T.block<3, 1>(0, 3);

    // Joint 7
    T = T * trans(0.088, 0.0, 0.0) * rotX(PI_2);
    joint_p[6] = T.block<3, 1>(0, 3);
    joint_z[6] = T.block<3, 1>(0, 2);
    T = T * rotZ(q[6]);
    Eigen::Vector3d p_link7 = T.block<3, 1>(0, 3);

    // Hand & TCP
    T = T * trans(0.0, 0.0, 0.107) * rotZ(-PI_4);
    Eigen::Vector3d p_hand = T.block<3, 1>(0, 3);

    T = T * trans(0.0, 0.0, 0.1034);
    Eigen::Vector3d p_tcp = T.block<3, 1>(0, 3);

    auto make_jacobian = [&](const Eigen::Vector3d& p_target, int active_joints) {
      Eigen::Matrix<double, 3, 7> J = Eigen::Matrix<double, 3, 7>::Zero();
      for (int j = 0; j < active_joints; ++j)
      {
        J.col(j) = joint_z[j].cross(p_target - joint_p[j]);
      }
      return J;
    };

    std::vector<LinkKinematics> out;
    out.reserve(10);
    out.push_back({"panda_link2_mid", p_link2_mid, make_jacobian(p_link2_mid, 2), 0.058});
    out.push_back({"panda_link3",     p_link3,     make_jacobian(p_link3,     3), 0.060});
    out.push_back({"panda_link4",     p_link4,     make_jacobian(p_link4,     4), 0.065});
    out.push_back({"panda_link4_low", p_link4_low, make_jacobian(p_link4_low, 4), 0.062});
    out.push_back({"panda_link4_mid", p_link4_mid, make_jacobian(p_link4_mid, 4), 0.060});
    out.push_back({"panda_link5",     p_link5,     make_jacobian(p_link5,     5), 0.058});
    out.push_back({"panda_link6",     p_link6,     make_jacobian(p_link6,     6), 0.055});
    out.push_back({"panda_link7",     p_link7,     make_jacobian(p_link7,     7), 0.055});
    out.push_back({"panda_hand",      p_hand,      make_jacobian(p_hand,      7), 0.070});
    out.push_back({"panda_tcp",       p_tcp,       make_jacobian(p_tcp,       7), 0.050});
    return out;
  }
};

} // namespace diff_moveit_controller
