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

"""Headless NERO bringup using vendor models and standard controllers."""

import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder
from nero_loom import urdf_zero_offsets


def _launch(context):
    mode = LaunchConfiguration("hardware").perform(context)
    if mode not in {"mock", "topics"}:
        raise ValueError("hardware must be mock or topics")
    if (
        mode == "topics"
        and LaunchConfiguration("command_topic").perform(context)
        != "/nero/controller_commands"
    ):
        raise ValueError("Topic hardware must route commands through the command gate")
    offset = LaunchConfiguration("tcp_offset_xyz").perform(context)
    rpy = LaunchConfiguration("tcp_offset_rpy").perform(context)
    config = (
        MoveItConfigsBuilder("agx_arm", package_name="agx_arm_moveit")
        .robot_description(
            file_path="config/agx_arm.urdf.xacro",
            mappings={
                "arm_type": "nero",
                "effector_type": "agx_gripper",
                "tcp_offset_xyz": offset,
                "tcp_offset_rpy": rpy,
            },
        )
        .robot_description_semantic(
            file_path="config/agx_arm.srdf.xacro",
            mappings={"arm_type": "nero", "effector_type": "agx_gripper"},
        )
        .robot_description_kinematics(file_path="config/kinematics.yaml")
        .joint_limits(file_path="config/joint_limits.yaml")
        .trajectory_execution(file_path="config/moveit_controllers_gripper.yaml")
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )
    config.trajectory_execution["moveit_simple_controller_manager"]["arm_controller"][
        "joints"
    ] = [f"joint{i}" for i in range(1, 8)]
    sensors_path = LaunchConfiguration("sensors_config").perform(context)
    config.sensors_3d = (
        yaml.safe_load(Path(sensors_path).read_text()) if sensors_path else {}
    )
    robot = ET.fromstring(config.robot_description["robot_description"])
    # Geometry only (FK/TF/MoveIt/IK); joint readings and commands stay raw.
    zero_offsets_file = LaunchConfiguration("joint_zero_offsets_file").perform(context)
    zero_offsets_log = []
    if zero_offsets_file:
        zero_offsets_log.append(
            LogInfo(
                msg=f"{zero_offsets_file}: "
                + urdf_zero_offsets.apply_offsets(
                    robot, urdf_zero_offsets.load_offsets(zero_offsets_file)
                )
            )
        )
    limits_file = LaunchConfiguration("joint_limits_file").perform(context)
    if limits_file:
        measured = yaml.safe_load(Path(limits_file).read_text())
        positions, speeds = measured["limits"], measured["max_velocity_rad_s"]
        if measured.get("unit") != "deg" or len(positions) != 7 or len(speeds) != 7:
            raise ValueError(
                "Expected seven measured degree limit pairs and rad/s speeds"
            )
        for i, (pair, speed) in enumerate(zip(positions, speeds), 1):
            if (
                len(pair) != 2
                or not all(math.isfinite(x) for x in (*pair, speed))
                or not pair[0] < pair[1]
                or speed <= 0
            ):
                raise ValueError("Invalid measured firmware limits")
            limit = robot.find(f"joint[@name='joint{i}']/limit")
            limit.set("lower", str(math.radians(pair[0])))
            limit.set("upper", str(math.radians(pair[1])))
            limit.set("velocity", str(min(float(limit.get("velocity")), speed)))
    # Keep the existing Loom geometry frame identical to the vendor base frame.
    ET.SubElement(robot, "link", name="nero_base")
    alias = ET.SubElement(robot, "joint", name="loom_base_alias", type="fixed")
    ET.SubElement(alias, "parent", link="base_link")
    ET.SubElement(alias, "child", link="nero_base")
    hardware = robot.find("ros2_control/hardware")
    plugin = hardware.find("plugin")
    if mode == "topics":
        plugin.text = "topic_based_ros2_control/TopicBasedSystem"
        for name, value in {
            "joint_commands_topic": LaunchConfiguration("command_topic").perform(
                context
            ),
            "joint_states_topic": "/feedback/joint_states",
            "trigger_joint_command_threshold": "-1",
        }.items():
            ET.SubElement(hardware, "param", name=name).text = value
    adapters = config.planning_pipelines["ompl"].get("request_adapters", "")
    config.planning_pipelines["ompl"]["request_adapters"] = " ".join(
        adapter
        for adapter in adapters.split()
        if not adapter.endswith("FixStartStateCollision")
    )
    config.planning_pipelines["ompl"]["start_state_max_bounds_error"] = 0.002
    config.robot_description["robot_description"] = ET.tostring(
        robot, encoding="unicode"
    )
    model = copy.deepcopy(robot)
    for control in model.findall("ros2_control"):
        model.remove(control)
    flange_source = {
        "kind": "solver_fk",
        "solver_id": "moveit_robot_state_fk:flange_link",
        "profile_hash": hashlib.sha256(ET.tostring(model)).hexdigest(),
    }
    limits = {}
    planning_limits = config.joint_limits["robot_description_planning"]["joint_limits"]
    for joint in robot.findall("joint"):
        limit = joint.find("limit")
        if limit is not None and "lower" in limit.attrib:
            limits[joint.attrib["name"]] = {
                name: float(limit.attrib[name])
                for name in ("lower", "upper", "velocity")
            }
            planning = planning_limits.get(joint.attrib["name"], {})
            if planning.get("has_velocity_limits"):
                limits[joint.attrib["name"]]["velocity"] = min(
                    limits[joint.attrib["name"]]["velocity"], planning["max_velocity"]
                )
            if planning.get("has_acceleration_limits"):
                limits[joint.attrib["name"]]["acceleration"] = planning[
                    "max_acceleration"
                ]
    share = Path(get_package_share_directory("nero_loom"))
    return [
        *zero_offsets_log,
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[config.robot_description],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[
                config.robot_description,
                str(share / "config/controllers.yaml"),
            ],
            output="screen",
        ),
        *[
            Node(
                package="controller_manager",
                executable="spawner",
                arguments=[name, "--controller-manager-timeout", "60"]
                + (
                    ["--inactive"]
                    if mode == "topics" and name != "joint_state_broadcaster"
                    else []
                ),
                output="screen",
            )
            for name in (
                "joint_state_broadcaster",
                "arm_controller",
                "gripper_controller",
            )
        ],
        *(
            [
                Node(
                    package="nero_loom",
                    executable="command_gate",
                    parameters=[
                        {
                            "joint_limits_json": json.dumps(limits),
                            "joint_limits_source": "firmware_file"
                            if limits_file
                            else "urdf",
                            "vendor_required": LaunchConfiguration("vendor_required"),
                        }
                    ],
                    output="screen",
                )
            ]
            if mode == "topics"
            else []
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            parameters=[
                config.to_dict(),
                {
                    "publish_robot_description_semantic": True,
                    "publish_planning_scene": True,
                    "publish_geometry_updates": True,
                    "publish_state_updates": True,
                    "publish_transforms_updates": True,
                },
            ],
            output="screen",
        ),
        Node(
            package="nero_loom",
            executable="runtime",
            name="nero_runtime",
            parameters=[
                {
                    "hardware_mode": mode,
                    "joint_limits_json": json.dumps(limits),
                    "joint_limits_source": "firmware_file" if limits_file else "urdf",
                    "joint_limits_sha256": hashlib.sha256(
                        Path(limits_file).read_bytes()
                    ).hexdigest()
                    if limits_file
                    else "",
                    "flange_source_json": json.dumps(flange_source),
                    "sensors_config_sha256": hashlib.sha256(
                        Path(sensors_path).read_bytes()
                    ).hexdigest()
                    if sensors_path
                    else "",
                    "replay_high": ParameterValue(
                        LaunchConfiguration("replay_high"), value_type=str
                    ),
                    "replay_wrist": ParameterValue(
                        LaunchConfiguration("replay_wrist"), value_type=str
                    ),
                }
            ],
            output="screen",
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "hardware", default_value="mock", choices=["mock", "topics"]
        ),
        DeclareLaunchArgument("tcp_offset_xyz", default_value="0 0 0"),
        DeclareLaunchArgument("tcp_offset_rpy", default_value="0 0 0"),
        DeclareLaunchArgument("replay_high", default_value=""),
        DeclareLaunchArgument("replay_wrist", default_value=""),
        DeclareLaunchArgument("sensors_config", default_value=""),
        DeclareLaunchArgument("joint_limits_file", default_value=""),
        DeclareLaunchArgument("joint_zero_offsets_file", default_value=""),
        DeclareLaunchArgument(
            "command_topic", default_value="/nero/controller_commands"
        ),
        DeclareLaunchArgument("vendor_required", default_value="true"),
        OpaqueFunction(function=_launch),
    ])
