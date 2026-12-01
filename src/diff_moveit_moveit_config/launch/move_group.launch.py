import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command


def load_yaml(package_name, file_path):
    package_path = get_package_share_directory(package_name)
    absolute_file_path = os.path.join(package_path, file_path)
    try:
        with open(absolute_file_path, 'r') as file:
            return yaml.safe_load(file)
    except Exception:
        return {}


def generate_launch_description():
    pkg_description = get_package_share_directory('diff_moveit_description')
    pkg_moveit = get_package_share_directory('diff_moveit_moveit_config')

    # Robot Description (URDF)
    xacro_file = os.path.join(pkg_description, 'urdf', 'franka_panda.urdf.xacro')
    robot_description_content = Command(['xacro ', xacro_file])
    robot_description = {'robot_description': robot_description_content}

    # Semantic Robot Description (SRDF)
    srdf_file = os.path.join(pkg_moveit, 'config', 'panda.srdf')
    with open(srdf_file, 'r') as f:
        robot_description_semantic = {'robot_description_semantic': f.read()}

    # Kinematics dictionary
    kinematics_data = load_yaml('diff_moveit_moveit_config', 'config/kinematics.yaml')
    robot_description_kinematics = {'robot_description_kinematics': kinematics_data}

    # Joint limits dictionary
    joint_limits_data = load_yaml('diff_moveit_moveit_config', 'config/joint_limits.yaml')
    robot_description_planning = {'robot_description_planning': joint_limits_data}

    # Planning Pipeline configuration (OMPL)
    ompl_planning_yaml = load_yaml('diff_moveit_moveit_config', 'config/ompl_planning.yaml')
    planning_pipelines_config = {
        'planning_pipelines': ['ompl'],
        'default_planning_pipeline': 'ompl',
        'ompl': ompl_planning_yaml,
    }

    # MoveIt Controller Manager Configuration
    moveit_controllers = {
        'moveit_simple_controller_manager': {
            'controller_names': ['diff_moveit_controller'],
            'diff_moveit_controller': {
                'action_ns': 'follow_joint_trajectory',
                'type': 'FollowJointTrajectory',
                'default': True,
                'joints': [
                    'panda_joint1',
                    'panda_joint2',
                    'panda_joint3',
                    'panda_joint4',
                    'panda_joint5',
                    'panda_joint6',
                    'panda_joint7',
                ],
            },
        },
        'moveit_controller_manager': 'moveit_simple_controller_manager/MoveItSimpleControllerManager',
    }

    trajectory_execution = {
        'moveit_manage_controllers': False,
        'trajectory_execution.allowed_execution_duration_scaling': 1.2,
        'trajectory_execution.allowed_goal_duration_margin': 0.5,
        'trajectory_execution.allowed_start_tolerance': 0.01,
    }

    # 3D OctoMap sensor pipeline configuration (enabled when moveit_ros_perception is installed)
    sensors_3d_data = {}
    try:
        get_package_share_directory('moveit_ros_perception')
        sensors_3d_data = load_yaml('diff_moveit_moveit_config', 'config/sensors_3d.yaml')
        sensors_3d_data['octomap_frame'] = 'world'
        sensors_3d_data['octomap_resolution'] = 0.02
    except Exception:
        pass

    # MoveGroup node
    move_group_node = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[
            robot_description,
            robot_description_semantic,
            robot_description_kinematics,
            robot_description_planning,
            planning_pipelines_config,
            moveit_controllers,
            trajectory_execution,
            sensors_3d_data,
            {
                'use_sim_time': True,
                'publish_monitored_planning_scene': True,
            }
        ]
    )

    return LaunchDescription([
        move_group_node,
    ])
