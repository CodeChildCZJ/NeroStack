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

"""Use the pinned SDK-v1 DaBai DCW driver with raw depth and software D2C."""

from pathlib import Path

import yaml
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
    fps = LaunchConfiguration("fps").perform(context)
    if fps not in ("5", "10", "15", "30"):
        raise ValueError("fps must be one of 5, 10, 15, 30")
    settings = yaml.safe_load(
        Path(LaunchConfiguration("config").perform(context)).read_text()
    )
    cameras = settings["cameras"]
    from nero_runtime.camera_calibration import validate_camera_files

    serials = [cameras[name].get("serial") for name in ("cam_high", "cam_wrist")]
    if (
        not all(isinstance(s, str) and s.strip() for s in serials)
        or len(set(serials)) != 2
    ):
        raise ValueError(
            "Two distinct, confirmed DaBai DCW serial numbers are required"
        )
    driver = (
        Path(get_package_share_directory("orbbec_camera"))
        / "launch/dabai_dcw.launch.py"
    )
    for camera in cameras.values():
        if not camera.get("color_info_url") or not camera.get("ir_info_url"):
            raise ValueError(
                "Explicit color/IR CameraInfo YAML URLs are required on DCW"
            )
        validate_camera_files(camera)
    return [
        Node(
            package="nero_loom",
            executable="camera_tf",
            parameters=[{"config": LaunchConfiguration("config")}],
        ),
        *[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(driver)),
                launch_arguments={
                    "camera_name": name,
                    "serial_number": cameras[name]["serial"],
                    "color_width": "640",
                    "color_height": "480",
                    "color_fps": fps,
                    "color_format": "RGB",
                    "depth_width": "640",
                    "depth_height": "480",
                    "depth_fps": fps,
                    "depth_format": "Y11",
                    "depth_registration": "false",
                    "enable_depth_scale": "true",
                    "enable_point_cloud": "false",
                    "enable_colored_point_cloud": "false",
                    "enable_d2c_viewer": "false",
                    "enable_color_undistortion": "false",
                    "publish_tf": "false",
                    "enable_soft_filter": "false",
                    "color_info_url": cameras[name].get("color_info_url") or "",
                    "ir_info_url": cameras[name]["ir_info_url"],
                }.items(),
            )
            for name in ("cam_high", "cam_wrist")
        ],
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config"),
        # Same rate for color and depth; 15 keeps the full stack within a laptop WSL.
        DeclareLaunchArgument("fps", default_value="30"),
        OpaqueFunction(function=_launch),
    ])
