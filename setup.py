from setuptools import find_packages, setup

package_name = 'ros2_camera_lidar_fusion'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/general_configuration.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cdonoso',
    maintainer_email='clemente.donosok@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'get_intrinsic_camera_calibration = ros2_camera_lidar_fusion.get_intrinsic_camera_calibration:main',
            'get_extrinsic_camera_calibration = ros2_camera_lidar_fusion.get_extrinsic_camera_calibration:main',
            'save_data = ros2_camera_lidar_fusion.save_sensor_data:main',
            'extract_points = ros2_camera_lidar_fusion.extract_points:main',
            'lidar_camera_projection = ros2_camera_lidar_fusion.lidar_camera_projection:main',
            'person_detector_3d = ros2_camera_lidar_fusion.person_detector_3d:main',
            'suspended_load_monitor = ros2_camera_lidar_fusion.suspended_load_monitor:main',
            'camera_subscriber = ros2_camera_lidar_fusion.camera_subscriber:main',
            'pcd_visualizer = ros2_camera_lidar_fusion.pcd_visualizer:main',
        ],
    },
)
