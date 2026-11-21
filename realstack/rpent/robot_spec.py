"""Serializable NERO robot description; contains no hardware handles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .capabilities import CapabilityContract, nero_capability_contracts
from .contracts import NERO_GRIPPER_MAX_M, SCHEMA_VERSION


@dataclass(frozen=True)
class JointSpec:
    name: str
    minimum_rad: float
    maximum_rad: float
    position_unit: str = "rad"
    velocity_unit: str = "rad/s"

    def __post_init__(self) -> None:
        if self.minimum_rad >= self.maximum_rad:
            raise ValueError("joint minimum must be below maximum")


@dataclass(frozen=True)
class GripperSpec:
    physical_unit: str = "m"
    minimum_m: float = 0.0
    maximum_m: float = NERO_GRIPPER_MAX_M
    model_min: float = 0.0
    model_max: float = 1.0
    closed_model_value: float = 0.0
    force_n: float = 5.0


@dataclass(frozen=True)
class CameraSpec:
    name: str
    serial: str
    width: int = 640
    height: int = 480
    fps: float = 30.0
    rgb_dtype: str = "uint8"
    rgb_layout: str = "HWC"
    color_order: str = "RGB"
    depth_dtype: str = "uint16"
    depth_unit: str = "mm"
    depth_invalid_value: int = 0
    depth_grid: str = "depth_sensor"


@dataclass(frozen=True)
class RobotSpec:
    schema_version: str
    robot_id: str
    model: str
    joint_specs: tuple[JointSpec, ...]
    gripper: GripperSpec
    cameras: tuple[CameraSpec, ...]
    control_rate_hz: float
    action_spaces: tuple[str, ...]
    observation_spaces: tuple[str, ...]
    capability_contracts: tuple[CapabilityContract, ...]
    metadata: Mapping[str, object]


def nero_robot_spec(robot_id: str = "nero", *, joint_limits_rad: tuple[tuple[float, float], ...] | None = None) -> RobotSpec:
    if joint_limits_rad is None:
        raise ValueError("joint_limits_rad must come from the active realstack safety profile")
    if len(joint_limits_rad) != 7:
        raise ValueError("joint_limits_rad must contain seven (min,max) pairs")
    return RobotSpec(
        schema_version=SCHEMA_VERSION,
        robot_id=robot_id,
        model="NERO-7DOF",
        joint_specs=tuple(
            JointSpec(f"joint_{index + 1}", float(bounds[0]), float(bounds[1]))
            for index, bounds in enumerate(joint_limits_rad)
        ),
        gripper=GripperSpec(),
        cameras=(
            CameraSpec("cam_high", "CHADB420053"),
            CameraSpec("cam_wrist", "CH2SA33006E"),
        ),
        control_rate_hz=30.0,
        action_spaces=("absolute_joint_chunk", "gripper", "hold", "cartesian_pose_unavailable"),
        observation_spaces=("joint_state", "dual_rgb", "raw_depth_optional", "registered_depth_optional"),
        capability_contracts=nero_capability_contracts(),
        metadata={
            "timebase": "host_monotonic_seconds",
            "vla_state_layout": "7_joint_rad+gripper_0_1",
            "gripper_conversion": "model_0_1_to_physical_0_0.076_m",
        },
    )
