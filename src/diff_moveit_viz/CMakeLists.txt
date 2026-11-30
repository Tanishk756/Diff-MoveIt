cmake_minimum_required(VERSION 3.8)
project(diff_moveit_viz)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(diff_moveit_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

add_executable(trajectory_manifold_viz src/trajectory_manifold_viz.cpp)
target_include_directories(trajectory_manifold_viz PUBLIC ${EIGEN3_INCLUDE_DIRS})
ament_target_dependencies(trajectory_manifold_viz
  rclcpp
  visualization_msgs
  diff_moveit_msgs
)

install(TARGETS trajectory_manifold_viz
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
