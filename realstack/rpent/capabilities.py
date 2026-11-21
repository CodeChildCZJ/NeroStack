"""Fail-closed capability graph for the RPent boundary."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterable, Mapping

from .errors import ErrorCode, RPentError


class CapabilitySupport(str, Enum):
    DECLARED = "DECLARED"
    UNSUPPORTED = "UNSUPPORTED"


class CapabilityState(str, Enum):
    AVAILABLE = "AVAILABLE"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"
    FAULTED = "FAULTED"


class CalibrationState(str, Enum):
    NOT_REQUIRED = "NOT_REQUIRED"
    VALID = "VALID"
    UNVERIFIED = "UNVERIFIED"
    MISSING = "MISSING"
    STALE = "STALE"
    INVALID = "INVALID"


class HealthState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    FAULTED = "FAULTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class CapabilityContract:
    capability_id: str
    requires: tuple[str, ...] = ()
    required_calibrations: tuple[str, ...] = ()
    support: CapabilitySupport = CapabilitySupport.DECLARED
    safety_critical: bool = False


@dataclass(frozen=True)
class CapabilityStatus:
    capability_id: str
    state: CapabilityState
    calibration: CalibrationState = CalibrationState.NOT_REQUIRED
    health: HealthState = HealthState.UNKNOWN
    reason_code: str | None = None
    detail: str | None = None
    causes: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    checked_at_monotonic_s: float = 0.0
    revision: int = 0
    valid_until_monotonic_s: float | None = None
    constraints: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CapabilitySnapshot:
    revision: int
    captured_at_monotonic_s: float
    items: Mapping[str, CapabilityStatus]

    def require(self, capability_id: str, *, allow_degraded: bool = False) -> CapabilityStatus:
        try:
            status = self.items[capability_id]
        except KeyError as exc:
            raise RPentError(
                ErrorCode.CAPABILITY_UNAVAILABLE,
                f"unknown capability {capability_id}",
                details={"capability_id": capability_id, "reason_code": "UNDECLARED"},
            ) from exc
        internally_valid = (
            status.health not in (HealthState.FAULTED, HealthState.UNKNOWN)
            and status.calibration not in (CalibrationState.MISSING, CalibrationState.STALE, CalibrationState.INVALID)
            and (
                status.calibration is not CalibrationState.UNVERIFIED
                or status.state is CapabilityState.DEGRADED
            )
            and (
                status.valid_until_monotonic_s is None
                or status.valid_until_monotonic_s > self.captured_at_monotonic_s
            )
        )
        okay = internally_valid and (
            status.state is CapabilityState.AVAILABLE
            or (allow_degraded and status.state is CapabilityState.DEGRADED)
        )
        if not okay:
            raise RPentError(
                ErrorCode.CAPABILITY_UNAVAILABLE,
                f"capability {capability_id} is {status.state.value}",
                details={
                    "capability_id": capability_id,
                    "state": status.state.value,
                    "reason_code": status.reason_code,
                    "causes": list(status.causes),
                },
            )
        return status


class CapabilityResolver:
    def __init__(self, contracts: Iterable[CapabilityContract]):
        contracts = tuple(contracts)
        self.contracts = {c.capability_id: c for c in contracts}
        if len(self.contracts) != len(contracts):
            raise ValueError("duplicate capability id")
        for contract in self.contracts.values():
            missing = set(contract.requires) - set(self.contracts)
            if missing:
                raise ValueError(f"{contract.capability_id} has undeclared dependencies {sorted(missing)}")
        self._check_cycles()

    def _check_cycles(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visiting:
                raise ValueError(f"capability dependency cycle at {name}")
            if name in visited:
                return
            visiting.add(name)
            for dep in self.contracts[name].requires:
                visit(dep)
            visiting.remove(name)
            visited.add(name)

        for name in self.contracts:
            visit(name)

    def resolve(
        self,
        declared: Mapping[str, CapabilityStatus],
        *,
        revision: int,
        captured_at_monotonic_s: float,
    ) -> CapabilitySnapshot:
        resolved: dict[str, CapabilityStatus] = {}

        def one(name: str) -> CapabilityStatus:
            if name in resolved:
                return resolved[name]
            contract = self.contracts[name]
            base = declared.get(name)
            if base is None:
                base = CapabilityStatus(
                    name,
                    CapabilityState.UNAVAILABLE,
                    reason_code="NOT_PROBED",
                    detail="runtime provider has not reported this capability",
                    checked_at_monotonic_s=captured_at_monotonic_s,
                    revision=revision,
                )
            if contract.support is CapabilitySupport.UNSUPPORTED:
                base = replace(base, state=CapabilityState.UNAVAILABLE, reason_code="UNSUPPORTED")
            if base.health is HealthState.FAULTED:
                base = replace(base, state=CapabilityState.FAULTED, reason_code="HEALTH_FAULTED")
            elif base.state in (CapabilityState.AVAILABLE, CapabilityState.DEGRADED) and base.health is HealthState.UNKNOWN:
                base = replace(base, state=CapabilityState.UNAVAILABLE, reason_code="HEALTH_UNKNOWN")
            elif base.calibration in (CalibrationState.MISSING, CalibrationState.STALE, CalibrationState.INVALID):
                base = replace(base, state=CapabilityState.UNAVAILABLE, reason_code=f"CALIBRATION_{base.calibration.value}")
            elif contract.required_calibrations and base.calibration is not CalibrationState.VALID:
                base = replace(base, state=CapabilityState.UNAVAILABLE, reason_code="MISSING_CALIBRATION")
            elif base.valid_until_monotonic_s is not None and base.valid_until_monotonic_s <= captured_at_monotonic_s:
                base = replace(base, state=CapabilityState.UNAVAILABLE, reason_code="EVIDENCE_EXPIRED")
            elif base.state is CapabilityState.AVAILABLE and base.calibration is CalibrationState.UNVERIFIED:
                base = replace(
                    base,
                    state=CapabilityState.DEGRADED,
                    reason_code=base.reason_code or "CALIBRATION_UNVERIFIED",
                )
            elif base.state is CapabilityState.AVAILABLE and base.health is HealthState.DEGRADED:
                base = replace(base, state=CapabilityState.DEGRADED, reason_code="HEALTH_DEGRADED")
            deps = [one(dep) for dep in contract.requires]
            bad = [d for d in deps if d.state in (CapabilityState.UNAVAILABLE, CapabilityState.FAULTED)]
            degraded = [d for d in deps if d.state is CapabilityState.DEGRADED]
            if bad:
                base = replace(
                    base,
                    state=CapabilityState.UNAVAILABLE,
                    reason_code="DEPENDENCY_UNAVAILABLE",
                    causes=tuple(d.capability_id for d in bad),
                )
            elif degraded and base.state is CapabilityState.AVAILABLE:
                base = replace(
                    base,
                    state=CapabilityState.DEGRADED,
                    reason_code="DEPENDENCY_DEGRADED",
                    causes=tuple(d.capability_id for d in degraded),
                )
            base = replace(
                base,
                checked_at_monotonic_s=captured_at_monotonic_s,
                revision=revision,
            )
            resolved[name] = base
            return base

        for capability_id in self.contracts:
            one(capability_id)
        return CapabilitySnapshot(revision, captured_at_monotonic_s, resolved)


def nero_capability_contracts() -> tuple[CapabilityContract, ...]:
    return (
        CapabilityContract("observe.joint_state", safety_critical=True),
        CapabilityContract("observe.gripper_state", safety_critical=True),
        CapabilityContract("observe.rgb.high"),
        CapabilityContract("observe.rgb.wrist"),
        CapabilityContract("observe.depth.raw.high"),
        CapabilityContract("observe.depth.raw.wrist"),
        CapabilityContract("calibration.depth_intrinsics.high"),
        CapabilityContract("calibration.depth_intrinsics.wrist"),
        CapabilityContract("calibration.color_intrinsics.high"),
        CapabilityContract("calibration.color_intrinsics.wrist"),
        CapabilityContract("calibration.T_color_depth.high"),
        CapabilityContract("calibration.T_color_depth.wrist"),
        CapabilityContract(
            "observe.depth.registered_color.high",
            requires=("observe.depth.raw.high", "calibration.depth_intrinsics.high", "calibration.color_intrinsics.high", "calibration.T_color_depth.high"),
        ),
        CapabilityContract(
            "observe.depth.registered_color.wrist",
            requires=("observe.depth.raw.wrist", "calibration.depth_intrinsics.wrist", "calibration.color_intrinsics.wrist", "calibration.T_color_depth.wrist"),
        ),
        # The legacy/global names are explicit high-camera aliases for upstream clients.
        CapabilityContract("observe.depth.raw", requires=("observe.depth.raw.high",)),
        CapabilityContract("calibration.depth_intrinsics", requires=("calibration.depth_intrinsics.high",)),
        CapabilityContract("calibration.color_intrinsics", requires=("calibration.color_intrinsics.high",)),
        CapabilityContract("calibration.T_color_depth", requires=("calibration.T_color_depth.high",)),
        CapabilityContract(
            "observe.depth.registered_color",
            requires=("observe.depth.registered_color.high",),
        ),
        CapabilityContract("control.joint_absolute", requires=("observe.joint_state",), safety_critical=True),
        CapabilityContract("control.gripper", requires=("observe.gripper_state",), safety_critical=True),
        CapabilityContract("policy.vla_joint", requires=("observe.rgb.high", "observe.rgb.wrist", "observe.joint_state", "observe.gripper_state", "control.joint_absolute"), safety_critical=True),
        CapabilityContract("calibration.T_base_cam_high", required_calibrations=("T_base_cam_high",)),
        CapabilityContract("calibration.T_ee_cam_wrist", required_calibrations=("T_ee_cam_wrist",)),
        CapabilityContract("calibration.T_tcp_flange", required_calibrations=("T_tcp_flange",)),
        CapabilityContract("kinematics.fk"),
        CapabilityContract("kinematics.ik", requires=("kinematics.fk",)),
        CapabilityContract("observe.tcp_pose", requires=("kinematics.fk", "calibration.T_tcp_flange")),
        CapabilityContract("observe.point_base.high", requires=("observe.depth.registered_color.high", "calibration.T_base_cam_high")),
        CapabilityContract("observe.point_base.wrist", requires=("observe.depth.registered_color.wrist", "kinematics.fk", "calibration.T_ee_cam_wrist")),
        CapabilityContract("control.cartesian", requires=("control.joint_absolute", "kinematics.ik", "observe.tcp_pose"), safety_critical=True),
    )


def unavailable_calibration(capability_id: str, artifact_id: str, *, detail: str | None = None) -> CapabilityStatus:
    return CapabilityStatus(
        capability_id,
        CapabilityState.UNAVAILABLE,
        calibration=CalibrationState.MISSING,
        health=HealthState.UNKNOWN,
        reason_code="MISSING_CALIBRATION",
        detail=detail or f"missing validated calibration artifact {artifact_id}",
    )
