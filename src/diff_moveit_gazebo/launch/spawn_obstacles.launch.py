from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    obstacle_speed = LaunchConfiguration('obstacle_speed')
    update_gazebo = LaunchConfiguration('update_gazebo')

    return LaunchDescription([
        DeclareLaunchArgument('obstacle_speed', default_value='0.8'),
        DeclareLaunchArgument('update_gazebo', default_value='true'),
        Node(
            executable='python3',
            arguments=[
                '/mnt/c/Users/droni/Desktop/robot/scripts/dynamic_obstacle_node.py',
                '--ros-args',
                '-p', ['obstacle_speed:=', obstacle_speed],
                '-p', ['update_gazebo:=', update_gazebo],
            ],
            output='screen',
        ),
    ])
