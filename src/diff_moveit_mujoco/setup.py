from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'diff_moveit_mujoco'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'models'), glob('models/*.xml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Diff-MoveIt Research Team',
    maintainer_email='researcher@robotics.org',
    description='MuJoCo workcell simulation and ROS 2 bridge for Diff-MoveIt.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'mujoco_sim_node = diff_moveit_mujoco.mujoco_sim_node:main',
        ],
    },
)
