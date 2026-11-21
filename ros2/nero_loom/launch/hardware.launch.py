# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Explicit physical entry point; loading this description opens no devices."""

import re
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch(context):
    firmware = LaunchConfiguration("fw_version").perform(context)
    speed = int(LaunchConfiguration("speed_percent").perform(context))
    effort = float(LaunchConfiguration("gripper_effort_n").perform(context))
    if not re.fullmatch(r"v\d{3,4}", firmware):
        raise ValueError("Explicit, measured fw_version=vXXX/vXXXX is required")
    if not 1 <= speed <= 100 or not 0.5 <= effort <= 3.0:
        raise ValueError("Require speed_percent=1..100 and gripper_effort_n=0.5..3")
    share = Path(get_package_share_directory("nero_loom"))
    return [
        Node(
            package="nero_loom",
            executable="vendor_feedback",
            parameters=[
                {
                    "arm_type": "nero",
                    "effector_type": "agx_gripper",
                    "can_port": LaunchConfiguration("can_port"),
                    "fw_version": firmware,
                    "auto_enable": False,
                    "control_enabled": False,
                    "fast_mode": False,
                    "speed_percent": speed,
                    "gripper_default_effort": effort,
                }
            ],
            output="screen",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / "launch/bringup.launch.py")),
            launch_arguments={
                "hardware": "topics",
                "vendor_required": "true",
                "tcp_offset_xyz": LaunchConfiguration("tcp_offset_xyz"),
                "tcp_offset_rpy": LaunchConfiguration("tcp_offset_rpy"),
                "sensors_config": LaunchConfiguration("sensors_config"),
                "joint_limits_file": LaunchConfiguration("joint_limits_file"),
                # D57: geometry-only joint zero offsets (DIVERGENCES #394); "" = off.
                "joint_zero_offsets_file": LaunchConfiguration(
                    "joint_zero_offsets_file"
                ),
            }.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("fw_version"),
        DeclareLaunchArgument("speed_percent"),
        DeclareLaunchArgument("can_port"),
        DeclareLaunchArgument("joint_limits_file"),
        DeclareLaunchArgument("gripper_effort_n", default_value="1.0"),
        DeclareLaunchArgument("tcp_offset_xyz", default_value="0 0 0"),
        DeclareLaunchArgument("tcp_offset_rpy", default_value="0 0 0"),
        DeclareLaunchArgument("sensors_config", default_value=""),
        DeclareLaunchArgument("joint_zero_offsets_file", default_value=""),
        OpaqueFunction(function=_launch),
    ])
