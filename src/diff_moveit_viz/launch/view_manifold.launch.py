import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_viz = get_package_share_directory('diff_moveit_viz')
    rviz_config_file = os.path.join(pkg_viz, 'config', 'diff_moveit_default.rviz')

    manifold_viz_node = Node(
        package='diff_moveit_viz',
        executable='trajectory_manifold_viz',
        output='screen'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config_file],
        output='screen'
    )

    return LaunchDescription([
        manifold_viz_node,
        rviz_node,
    ])
