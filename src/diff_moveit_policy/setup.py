from setuptools import find_packages, setup

package_name = 'diff_moveit_policy'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/checkpoints', ['checkpoints/diff_moveit_policy.pt']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Diff-MoveIt Research Team',
    maintainer_email='researcher@robotics.org',
    description='Visual diffusion policy engine for Diff-MoveIt',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'diffusion_server = diff_moveit_policy.ros_node.diffusion_server_node:main',
            'vision_preprocess = diff_moveit_policy.ros_node.vision_preprocess_node:main',
            'collect_demonstrations = diff_moveit_policy.dataset.collect_demonstrations:main',
            'train_diffusion = diff_moveit_policy.training.train_diffusion:main',
        ],
    },
)
