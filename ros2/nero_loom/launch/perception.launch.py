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

"""Compose standard rectification, depth registration and colored point clouds."""

import sys
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch(context):
    path = Path(LaunchConfiguration("config").perform(context))
    settings = yaml.safe_load(path.read_text())
    components, nodes = [], []
    for name, camera in settings["cameras"].items():
        if name not in {"cam_high", "cam_wrist"}:
            raise ValueError(f"Unknown camera: {name}")
        prefix = f"/nero/{name}"
        raw = camera["input_namespace"].rstrip("/")
        if not raw.startswith("/") or raw == prefix:
            raise ValueError("Raw input requires a separate absolute namespace")
        color_info = camera.get("color_info", f"{raw}/color/camera_info")
        depth_info = camera.get("depth_info", f"{raw}/depth/camera_info")
        rect_color = f"{prefix}/image_raw"
        rect_depth = f"{prefix}/depth_rect"
        # Site-measured depth correction (DIVERGENCES #404); 1.0 keeps the original graph.
        depth_scale = float(camera.get("depth_scale", 1.0))
        rectified_depth = rect_depth if depth_scale == 1.0 else f"{prefix}/depth_rect_unscaled"
        for kind, image, info, output in (
            (
                "color",
                camera.get("color_image", f"{raw}/color/image_raw"),
                color_info,
                rect_color,
            ),
            (
                "depth",
                camera.get("depth_image", f"{raw}/depth/image_raw"),
                depth_info,
                rectified_depth,
            ),
        ):
            components.append(
                Node(
                    package="nero_image_proc",
                    executable="rectify_node",
                    name=f"{name}_{kind}_rectify",
                    parameters=[
                        {"interpolation": 1 if kind == "color" else 0, "queue_size": 10}
                    ],
                    remappings=[
                        ("image", image),
                        ("camera_info", info),
                        ("image_rect", output),
                    ],
                )
            )
        if depth_scale != 1.0:
            # Run from source (PYTHONPATH) so no colcon rebuild is needed for the site fix.
            nodes.append(
                ExecuteProcess(
                    cmd=[
                        sys.executable, "-m", "nero_loom.depth_scale", "--ros-args",
                        "-r", f"__node:={name}_depth_scale",
                        "-p", f"scale:={depth_scale}",
                        "-r", f"depth_in:={rectified_depth}",
                        "-r", f"depth_out:={rect_depth}",
                    ],
                    output="screen",
                )
            )
        components.append(
            Node(
                package="depth_image_proc",
                executable="register_node",
                name=f"{name}_register",
                parameters=[{"fill_upsampling_holes": False, "queue_size": 10}],
                remappings=[
                    ("depth/image_rect", rect_depth),
                    ("depth/camera_info", depth_info),
                    ("rgb/camera_info", color_info),
                    ("depth_registered/image_rect", f"{prefix}/depth_registered"),
                    ("depth_registered/camera_info", f"{prefix}/registration_info"),
                ],
            )
        )
        nodes.append(
            Node(
                package="nero_loom",
                executable="rectified_info",
                name=f"{name}_rectified_info",
                remappings=[
                    ("image_rect", rect_color),
                    ("camera_info", color_info),
                    ("camera_info_rect", f"{prefix}/camera_info"),
                ],
                output="screen",
            )
        )
        if camera.get("pointcloud", True):
            components.append(
                Node(
                    package="depth_image_proc",
                    executable="point_cloud_xyzrgb_node",
                    name=f"{name}_pointcloud",
                    parameters=[{"queue_size": 10}],
                    remappings=[
                        ("depth_registered/image_rect", f"{prefix}/depth_registered"),
                        ("rgb/image_rect_color", rect_color),
                        ("rgb/camera_info", f"{prefix}/camera_info"),
                        ("points", f"{prefix}/points"),
                    ],
                )
            )
    # Standalone standard executables avoid Humble's container unload crash.
    return [*components, *nodes]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config"),
        OpaqueFunction(function=_launch),
    ])
