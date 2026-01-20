import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    # Helper to get current directory or external paths
    # For now, we assume the model is in /home/ubuntu/Documents/ros_jetson/models/test_model.onnx
    # Ideally, we should not hardcode the absolute path if possible, but the model is outside the package.
    # We will declare a launch argument for it.
    
    # Default model path
    default_model_path = '/home/ubuntu/Documents/ros_jetson/models/test_model.onnx'

    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value=default_model_path,
        description='Absolute path to the Main ONNX model file'
    )

    seg_model_path_arg = DeclareLaunchArgument(
        'seg_model_path',
        default_value='',
        description='Absolute path to the Segmentation YOLO ONNX model file (Optional)'
    )

    inference_node = Node(
        package='vision_inference',
        executable='inference_node',
        name='vision_inference_node',
        output='screen',
        parameters=[
            {'model_path': LaunchConfiguration('model_path')},
            {'seg_model_path': LaunchConfiguration('seg_model_path')}
        ]
    )

    return LaunchDescription([
        model_path_arg,
        seg_model_path_arg,
        inference_node
    ])
