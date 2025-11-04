#!/usr/bin/env python3
import os
 
from launch import LaunchDescription
from launch_ros.actions import Node
 
def generate_launch_description():
    return LaunchDescription([
        Node(
            package='perception_cv',
            executable='aruco_cv',
            name='aruco_cv',
            output='screen'
        ),
        Node(
            package='perception_cv',
            executable='dice_cv',
            name='dice_cv',
            output='screen'
        ),
        Node(
            package='moveit_path_planner',
            executable='moveit_path_planning_server',
            name='moveit_path_planning_server',
            output='screen'
        ),
        Node(
            package='brain',
            executable='brain_node',
            name='brain_node',
            output='screen'
        ),
    ])