"""Transport-neutral RPent observation, action, reset and RPC contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import numpy as np

from .capabilities import CapabilitySnapshot
from .errors import ErrorCode, RPentError

SCHEMA_VERSION = "nero.rpent.v1"
NERO_JOINT_COUNT = 7
NERO_GRIPPER_MAX_M = 0.076
NERO_VLA_MODEL_HORIZON = 10
NERO_VLA_EXECUTION_HORIZON = 8


class EnvLifecycle(str, Enum):
    CREATED = "CREATED"
    ACQUIRED = "ACQUIRED"
    READY = "READY"
    RUNNING = "RUNNING"
    HOLD = "HOLD"
    FAULT = "FAULT"
    CLOSED = "CLOSED"


class ResetMode(str, Enum):
    LOGICAL = "LOGICAL"
    HOME = "HOME"
    SCENE = "SCENE"
    RECOVER = "RECOVER"


class VLAResultStatus(str, Enum):
    COMPLETED = "COMPLETED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    HELD = "HELD"
    TAKEN_OVER = "TAKEN_OVER"
    FAULTED = "FAULTED"
    POLICY_TIMEOUT = "POLICY_TIMEOUT"
    OBSERVATION_STALE = "OBSERVATION_STALE"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class MutationContext:
    session_id: str
    fencing_token: int
    request_id: str
    idempotency_key: str
    expected_env_revision: int
    deadline_monotonic_s: float

    def __post_init__(self) -> None:
        if not all((self.session_id, self.request_id, self.idempotency_key)):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "mutation identifiers must be non-empty")
        if self.fencing_token <= 0 or self.expected_env_revision < 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "invalid fencing token or environment revision")
        if not np.isfinite(self.deadline_monotonic_s):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "deadline must be finite monotonic time")


@dataclass(frozen=True)
class AbsoluteJointChunk:
    positions_rad: np.ndarray
    gripper_opening_m: np.ndarray
    rate_hz: float = 30.0
    source_observation_seq: int | None = None
    action_id: str = ""

    def __post_init__(self) -> None:
        q = np.asarray(self.positions_rad, dtype=np.float64)
        g = np.asarray(self.gripper_opening_m, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != NERO_JOINT_COUNT or q.shape[0] == 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, f"positions_rad must have shape [N,7], got {q.shape}")
        if g.shape != (q.shape[0],):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, f"gripper_opening_m must have shape [{q.shape[0]}], got {g.shape}")
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(g)):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "action chunk contains non-finite values")
        if np.any(g < 0.0) or np.any(g > NERO_GRIPPER_MAX_M):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, f"gripper opening must be in [0,{NERO_GRIPPER_MAX_M}] m")
        if not np.isfinite(self.rate_hz) or self.rate_hz <= 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "rate_hz must be finite and positive")
        q = q.copy()
        q.flags.writeable = False
        g = g.copy()
        g.flags.writeable = False
        object.__setattr__(self, "positions_rad", q)
        object.__setattr__(self, "gripper_opening_m", g)


@dataclass(frozen=True)
class ObservationDescriptor:
    artifact_ref: str
    t_capture_monotonic_s: float
    t_receive_monotonic_s: float
    sequence: int
    age_s: float
    fresh: bool
    shape: tuple[int, ...]
    dtype: str
    unit: str | None = None
    frame: str | None = None
    color_order: str | None = None
    invalid_value: int | float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        numeric = (self.t_capture_monotonic_s, self.t_receive_monotonic_s, self.age_s)
        if not all(np.isfinite(value) for value in numeric):
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "observation times and age must be finite")
        if self.sequence < 0 or self.age_s < 0 or any(size <= 0 for size in self.shape):
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid observation sequence, age or shape")
        if self.t_receive_monotonic_s < self.t_capture_monotonic_s:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "observation receive time precedes capture time")
        if not self.artifact_ref or not self.dtype:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "observation artifact_ref and dtype are required")


@dataclass(frozen=True)
class EnvState:
    schema_version: str
    env_id: str
    robot_id: str
    revision: int
    lifecycle: EnvLifecycle
    captured_at_monotonic_s: float
    observations: Mapping[str, ObservationDescriptor]
    joint_position_rad: tuple[float, ...]
    joint_velocity_rad_s: tuple[float, ...] | None
    gripper_opening_m: float
    capability_snapshot: CapabilitySnapshot
    safety_state: str
    control_source: str
    lease_owner: str | None = None
    episode_id: str | None = None
    episode_step: int = 0
    episode_budget_remaining: int | None = None
    proposed_action_ref: str | None = None
    filtered_action_ref: str | None = None
    executed_action_ref: str | None = None
    fault: Mapping[str, Any] | None = None
    takeover_active: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, f"unsupported schema {self.schema_version}")
        if self.revision < 0 or self.captured_at_monotonic_s < 0 or not np.isfinite(self.captured_at_monotonic_s):
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid environment revision or capture time")
        if len(self.joint_position_rad) != NERO_JOINT_COUNT or not np.all(np.isfinite(self.joint_position_rad)):
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "joint_position_rad must contain 7 finite values")
        if self.joint_velocity_rad_s is not None and (
            len(self.joint_velocity_rad_s) != NERO_JOINT_COUNT
            or not np.all(np.isfinite(self.joint_velocity_rad_s))
        ):
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "joint_velocity_rad_s must contain 7 finite values")
        if not np.isfinite(self.gripper_opening_m) or self.gripper_opening_m < 0.0:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "measured gripper opening must be finite and nonnegative")
        if self.capability_snapshot.revision != self.revision:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "capability and environment revisions must match")
        if self.episode_step < 0 or (self.episode_budget_remaining is not None and self.episode_budget_remaining < 0):
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid episode counters")


@dataclass(frozen=True)
class ResetRequest:
    mode: ResetMode
    operator_ack_id: str | None = None
    scene_checklist_ref: str | None = None



@dataclass(frozen=True)
class VLAActRequest:
    mutation: MutationContext
    task_text: str
    policy_ref: str
    step_budget: int
    episode_budget_limit: int
    inference_timeout_s: float
    execution_deadline_s: float
    first_inference_timeout_s: float = 30.0
    start_precondition: str = "HOME_START_REQUIRED"
    executor_profile: str = "realstack"

    def __post_init__(self) -> None:
        if not self.task_text or not self.policy_ref:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "task_text and policy_ref are required")
        if self.step_budget <= 0 or self.episode_budget_limit <= 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "VLA budgets must be positive")
        if (
            self.inference_timeout_s <= 0
            or self.first_inference_timeout_s <= 0
            or self.execution_deadline_s <= 0
        ):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "VLA timeouts must be positive")
