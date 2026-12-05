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

"""Pinned SDK/firmware limit constants and validator shared by runtime and ROS nodes.

Pure Python (stdlib only): no ROS, pyAgxArm or private Agent imports. Both
``nero_runtime.ros_vla_planner`` and ``ros2/nero_loom`` import these values from
here so the pure runtime package never depends on the ROS colcon package.
"""

from __future__ import annotations

import math

SDK_REVISION = "d90e234ba8e408cfa964b38aa9120b3131fc9f85"
SDK_PYTHON_SHA256 = "a02fb642e953be5ca7fd6a253ebae6d4bd610b4a56239b0a93b5d75c5d487f91"
# Read on 2026-11-11; speed was unchanged by the position-limit adjustment.
FIRMWARE_MAX_SPEED_RAD_S = (3.14, 3.14, 3.14, 3.14, 3.92, 3.92, 3.92)
# Firmware stores position limits in whole degrees, so a configured decimal table
# matches the firmware readback within 0.5 deg.
FIRMWARE_LIMIT_ROUNDING_RAD = math.radians(0.5) + 1e-6


def vla_velocity_caps(evidence, joint_limits):
    """Validate the same position table and rad/s evidence on both runtime and ROS sides."""
    if (
        not isinstance(evidence, dict)
        or evidence.get("available") is not True
        or evidence.get("source") != "pyAgxArm.get_joint_angle_vel_limits"
        or evidence.get("position_unit") != "rad"
        or evidence.get("velocity_unit") != "rad/s"
        or evidence.get("joint_names") != [f"joint{i}" for i in range(1, 8)]
    ):
        raise ValueError("verified firmware motion evidence is required for VLA")
    percent = evidence.get("speed_percent")
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("invalid firmware speed_percent evidence")
    speeds, bounds = evidence.get("max_speed_rad_s"), evidence.get("position_bounds")
    if (
        not isinstance(speeds, list)
        or not isinstance(bounds, list)
        or not (len(speeds) == len(bounds) == 7)
    ):
        raise ValueError("firmware motion evidence must cover seven joints")
    caps = []
    for index, expected in enumerate(FIRMWARE_MAX_SPEED_RAD_S):
        speed = float(speeds[index])
        pair = bounds[index]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid firmware position evidence")
        lower, upper = map(float, pair)
        configured = joint_limits.get(f"joint{index + 1}", {})
        if (
            not all(math.isfinite(x) for x in (speed, lower, upper))
            or lower >= upper
            or not math.isclose(speed, expected, rel_tol=0.02, abs_tol=0.01)
            or not all(
                math.isclose(
                    configured.get(key, float("nan")),
                    value,
                    abs_tol=FIRMWARE_LIMIT_ROUNDING_RAD,
                )
                for key, value in (("lower", lower), ("upper", upper))
            )
        ):
            raise ValueError("firmware and configured VLA limit tables differ")
        caps.append(speed * percent / 100.0)
    return caps


__all__ = [
    "FIRMWARE_LIMIT_ROUNDING_RAD",
    "FIRMWARE_MAX_SPEED_RAD_S",
    "SDK_PYTHON_SHA256",
    "SDK_REVISION",
    "vla_velocity_caps",
]
