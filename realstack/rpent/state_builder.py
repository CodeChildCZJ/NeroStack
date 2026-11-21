"""Build atomic EnvState values from an injected realstack snapshot view."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Any

from .capabilities import CapabilitySnapshot
from .contracts import EnvLifecycle, EnvState, ObservationDescriptor, SCHEMA_VERSION
from .errors import ErrorCode, RPentError


@dataclass(frozen=True)
class RuntimeView:
    env_id: str
    robot_id: str
    revision: int
    lifecycle: EnvLifecycle
    captured_at_monotonic_s: float
    joint_position_rad: tuple[float, ...]
    joint_velocity_rad_s: tuple[float, ...] | None
    gripper_opening_m: float
    safety_state: str
    control_source: str
    observations: Mapping[str, ObservationDescriptor]
    capability_snapshot: CapabilitySnapshot
    lease_owner: str | None = None
    episode_id: str | None = None
    episode_step: int = 0
    episode_budget_remaining: int | None = None
    action_trace: Mapping[str, str | None] | None = None
    fault: Mapping[str, Any] | None = None
    takeover_active: bool = False


class SnapshotProvider(Protocol):
    def capture_runtime_view(self) -> RuntimeView: ...


class StateBuilder:
    def __init__(self, provider: SnapshotProvider, *, max_sensor_skew_s: float = 0.1):
        self.provider = provider
        self.max_sensor_skew_s = float(max_sensor_skew_s)

    def build(self, *, require_fresh: tuple[str, ...] = (), require_synchronized: bool = False) -> EnvState:
        view = self.provider.capture_runtime_view()
        for name in require_fresh:
            descriptor = view.observations.get(name)
            if descriptor is None or not descriptor.fresh:
                raise RPentError(
                    ErrorCode.OBSERVATION_STALE,
                    f"required observation {name} is missing or stale",
                    details={"observation": name},
                )
        if require_synchronized and view.observations:
            captures = [item.t_capture_monotonic_s for item in view.observations.values()]
            skew = max(captures) - min(captures)
            if skew > self.max_sensor_skew_s:
                raise RPentError(
                    ErrorCode.OBSERVATION_UNSYNCED,
                    "sensor snapshot exceeds the allowed capture skew",
                    details={"skew_s": skew, "maximum_s": self.max_sensor_skew_s},
                )
        trace = view.action_trace or {}
        return EnvState(
            schema_version=SCHEMA_VERSION,
            env_id=view.env_id,
            robot_id=view.robot_id,
            revision=view.revision,
            lifecycle=view.lifecycle,
            captured_at_monotonic_s=view.captured_at_monotonic_s,
            observations=view.observations,
            joint_position_rad=view.joint_position_rad,
            joint_velocity_rad_s=view.joint_velocity_rad_s,
            gripper_opening_m=view.gripper_opening_m,
            capability_snapshot=view.capability_snapshot,
            safety_state=view.safety_state,
            control_source=view.control_source,
            lease_owner=view.lease_owner,
            episode_id=view.episode_id,
            episode_step=view.episode_step,
            episode_budget_remaining=view.episode_budget_remaining,
            proposed_action_ref=trace.get("proposed"),
            filtered_action_ref=trace.get("filtered"),
            executed_action_ref=trace.get("executed"),
            fault=view.fault,
            takeover_active=view.takeover_active,
        )
