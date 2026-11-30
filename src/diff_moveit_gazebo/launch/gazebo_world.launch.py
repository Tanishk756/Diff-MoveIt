import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node


def generate_launch_description():
    pkg_gazebo = get_package_share_directory('diff_moveit_gazebo')
    pkg_description = get_package_share_directory('diff_moveit_description')

    world_path = os.path.join(pkg_gazebo, 'worlds', 'tabletop_assembly.sdf')
    xacro_file = os.path.join(pkg_description, 'urdf', 'franka_panda.urdf.xacro')

    gui = LaunchConfiguration('gui')
    declare_gui_cmd = DeclareLaunchArgument(
        'gui',
        default_value='true',
        description='Whether to start the Gazebo GUI (true) or headless server (false)'
    )

    # Convert Xacro to URDF command
    robot_description_content = Command(['xacro ', xacro_file])

    # Ensure Gazebo/Ignition Sim finds ros2_control system plugins in /opt/ros/humble/lib
    ros_plugin_path = '/opt/ros/humble/lib'
    current_ign_path = os.environ.get('IGN_GAZEBO_SYSTEM_PLUGIN_PATH', '')
    new_ign_path = f"{ros_plugin_path}:{current_ign_path}" if current_ign_path else ros_plugin_path

    set_ign_plugin_path = SetEnvironmentVariable('IGN_GAZEBO_SYSTEM_PLUGIN_PATH', new_ign_path)
    set_gz_plugin_path = SetEnvironmentVariable('GZ_SIM_SYSTEM_PLUGIN_PATH', new_ign_path)
    model_paths = f"/opt/ros/humble/share:{pkg_description}/share"
    set_ign_resource_path = SetEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH', model_paths)
    set_gz_resource_path = SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', model_paths)
    set_qt_platform = SetEnvironmentVariable('QT_QPA_PLATFORM', 'xcb')

    # Robot State Publisher Node
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_content, 'use_sim_time': True}]
    )

    # Launch Ignition Gazebo with GUI (using OGRE 1 to prevent WSL2 GL3PlusTextureGpu copyTo crash)
    gazebo_gui_sim = ExecuteProcess(
        cmd=['ign', 'gazebo', '-r', world_path, '--render-engine', 'ogre'],
        output='screen',
        additional_env={
            'IGN_GAZEBO_SYSTEM_PLUGIN_PATH': new_ign_path,
            'IGN_GAZEBO_RESOURCE_PATH': '/opt/ros/humble/share',
            'GZ_SIM_RESOURCE_PATH': '/opt/ros/humble/share'
        },
        condition=IfCondition(gui)
    )

    # Launch Ignition Gazebo headless (server only)
    gazebo_server_sim = ExecuteProcess(
        cmd=['ign', 'gazebo', '-s', '-r', world_path],
        output='screen',
        additional_env={
            'IGN_GAZEBO_SYSTEM_PLUGIN_PATH': new_ign_path,
            'IGN_GAZEBO_RESOURCE_PATH': '/opt/ros/humble/share',
            'GZ_SIM_RESOURCE_PATH': '/opt/ros/humble/share'
        },
        condition=UnlessCondition(gui)
    )

    # ROS-GZ Bridge for Clock, Joint States and Camera
    gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
            '/wrist_camera/image@sensor_msgs/msg/Image[ignition.msgs.Image',
            '/wrist_camera/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image',
            '/wrist_camera/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
            '/third_person_camera/image@sensor_msgs/msg/Image[ignition.msgs.Image',
        ],
        output='screen'
    )

    return LaunchDescription([
        declare_gui_cmd,
        set_ign_plugin_path,
        set_gz_plugin_path,
        set_ign_resource_path,
        set_gz_resource_path,
        set_qt_platform,
        robot_state_publisher,
        gazebo_gui_sim,
        gazebo_server_sim,
        gz_bridge,
    ])
