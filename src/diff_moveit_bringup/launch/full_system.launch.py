import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    pkg_gazebo = get_package_share_directory('diff_moveit_gazebo')
    pkg_moveit = get_package_share_directory('diff_moveit_moveit_config')
    pkg_controller = get_package_share_directory('diff_moveit_controller')
    pkg_viz = get_package_share_directory('diff_moveit_viz')

    rviz_config_file = os.path.join(pkg_viz, 'config', 'diff_moveit_default.rviz')
    use_rviz = LaunchConfiguration('use_rviz')
    gazebo_gui = LaunchConfiguration('gazebo_gui')

    declare_use_rviz_cmd = DeclareLaunchArgument(
        'use_rviz',
        default_value='true',
        description='Whether to launch RViz2 alongside the full system'
    )

    declare_gazebo_gui_cmd = DeclareLaunchArgument(
        'gazebo_gui',
        default_value='true',
        description='Whether to launch Gazebo 3D simulation GUI window'
    )

    set_qt_platform = SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb')

    # 1. Gazebo World + Robot Spawn (with GUI enabled by default)
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo, 'launch', 'gazebo_world.launch.py')
        ),
        launch_arguments={'gui': gazebo_gui}.items()
    )

    # 2. Spawn ros2_control Controllers after robot is spawned
    joint_state_broadcaster_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager', '--controller-manager-timeout', '30'],
        output='screen'
    )

    diff_moveit_controller_spawner = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['diff_moveit_controller', '--controller-manager', '/controller_manager', '--controller-manager-timeout', '30'],
        output='screen'
    )

    # 3. MoveIt 2 Planning Scene Monitor
    move_group_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_moveit, 'launch', 'move_group.launch.py')
        )
    )

    # 4. PyTorch Visual Diffusion Policy Node (~30 Hz)
    diffusion_server_node = Node(
        package='diff_moveit_policy',
        executable='diffusion_server',
        output='screen',
        parameters=[{'device': 'cuda', 'horizon': 24, 'dt': 0.0333}]
    )

    # 5. RViz 2 Manifold & Telemetry Visualizer
    manifold_viz_node = Node(
        package='diff_moveit_viz',
        executable='trajectory_manifold_viz',
        output='screen'
    )

    # 6. Environment Reset Node (for Automated Benchmarking)
    env_reset_node = Node(
        executable='python3',
        arguments=['/mnt/c/Users/droni/Desktop/robot/scripts/environment_reset_node.py'],
        output='screen'
    )

    # 6b. Dynamic Obstacle Publisher & Gazebo Pose Sync (50 Hz)
    dynamic_obstacle_node = Node(
        executable='python3',
        arguments=['/mnt/c/Users/droni/Desktop/robot/scripts/dynamic_obstacle_node.py'],
        output='screen'
    )

    # 6c. Live 3D WebGL Visualizer (http://localhost:8090 - bypasses WSLg)
    web_viz_node = Node(
        executable='python3',
        arguments=['/mnt/c/Users/droni/Desktop/robot/scripts/web_3d_visualizer.py'],
        output='screen'
    )

    # 7. RViz 2 GUI (Opens promptly at T+2.5s)
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config_file],
        output='screen',
        condition=IfCondition(use_rviz)
    )

    return LaunchDescription([
        set_qt_platform,
        declare_use_rviz_cmd,
        declare_gazebo_gui_cmd,
        gazebo_launch,
        TimerAction(
            period=2.5,
            actions=[rviz_node]
        ),
        TimerAction(
            period=5.0,
            actions=[joint_state_broadcaster_spawner]
        ),
        TimerAction(
            period=6.0,
            actions=[diff_moveit_controller_spawner]
        ),
        TimerAction(
            period=7.0,
            actions=[move_group_launch, diffusion_server_node, manifold_viz_node, env_reset_node, dynamic_obstacle_node, web_viz_node]
        ),
    ])
