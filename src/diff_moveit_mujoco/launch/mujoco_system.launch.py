import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_description = get_package_share_directory('diff_moveit_description')
    pkg_viz = get_package_share_directory('diff_moveit_viz')

    xacro_file = os.path.join(pkg_description, 'urdf', 'franka_panda.urdf.xacro')
    rviz_config_file = os.path.join(pkg_viz, 'config', 'diff_moveit_default.rviz')
    robot_description_content = Command(['xacro ', xacro_file])

    gui = LaunchConfiguration('gui')
    use_rviz = LaunchConfiguration('use_rviz')

    return LaunchDescription([
        SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb'),
        DeclareLaunchArgument('gui', default_value='true', description='Launch MuJoCo 3D viewer'),
        DeclareLaunchArgument('use_rviz', default_value='true', description='Launch RViz 2 alongside MuJoCo'),

        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_description_content, 'use_sim_time': False}],
        ),
        Node(
            package='diff_moveit_mujoco',
            executable='mujoco_sim_node',
            output='screen',
            parameters=[{'gui': gui}],
        ),
        Node(
            package='diff_moveit_controller',
            executable='safety_filter_node',
            output='screen',
        ),
        Node(
            executable='python3',
            arguments=['/mnt/c/Users/droni/Desktop/robot/scripts/dynamic_obstacle_node.py', '--ros-args', '-p', 'update_gazebo:=false'],
            output='screen',
        ),
        Node(
            package='diff_moveit_policy',
            executable='diffusion_server',
            output='screen',
            parameters=[{'device': 'cuda', 'horizon': 24, 'dt': 0.0333}],
        ),
        Node(
            package='diff_moveit_viz',
            executable='trajectory_manifold_viz',
            output='screen',
        ),
        Node(
            executable='python3',
            arguments=['/mnt/c/Users/droni/Desktop/robot/scripts/web_3d_visualizer.py'],
            output='screen',
        ),
        TimerAction(
            period=2.0,
            actions=[
                Node(
                    package='rviz2',
                    executable='rviz2',
                    arguments=['-d', rviz_config_file],
                    output='screen',
                    condition=IfCondition(use_rviz),
                )
            ],
        ),
    ])
