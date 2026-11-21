"""Capability and side-effect metadata for the RPent-compatible toolkit."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .capabilities import CapabilitySnapshot


class SideEffect(str, Enum):
    READ_ONLY = "READ_ONLY"
    POLICY_INTENT = "POLICY_INTENT"
    OPERATOR_GATED = "OPERATOR_GATED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    required_capabilities: tuple[str, ...]
    side_effect: SideEffect
    requires_lease: bool
    allow_degraded: bool = False

    def preflight(self, capabilities: CapabilitySnapshot) -> None:
        for capability_id in self.required_capabilities:
            capabilities.require(capability_id, allow_degraded=self.allow_degraded)


class Toolkit:
    def __init__(self, specs: tuple[ToolSpec, ...]):
        self.specs: Mapping[str, ToolSpec] = {spec.name: spec for spec in specs}
        if len(self.specs) != len(specs):
            raise ValueError("duplicate tool name")

    def preflight(self, name: str, capabilities: CapabilitySnapshot) -> ToolSpec:
        spec = self.specs[name]
        spec.preflight(capabilities)
        return spec


def nero_toolkit() -> Toolkit:
    return Toolkit((
        ToolSpec("robot.describe", (), SideEffect.READ_ONLY, False),
        ToolSpec("robot.capabilities", (), SideEffect.READ_ONLY, False),
        ToolSpec("env.observe", ("observe.joint_state",), SideEffect.READ_ONLY, False),
        ToolSpec("env.logical_reset", (), SideEffect.POLICY_INTENT, True),
        ToolSpec("env.home", ("control.joint_absolute",), SideEffect.OPERATOR_GATED, True),
        ToolSpec("env.scene_reset", (), SideEffect.OPERATOR_GATED, True),
        ToolSpec("env.recover", (), SideEffect.OPERATOR_GATED, True),
        ToolSpec("env.step", ("control.joint_absolute",), SideEffect.POLICY_INTENT, True),
        ToolSpec("env.vla_act", ("policy.vla_joint",), SideEffect.POLICY_INTENT, True),
        ToolSpec("control.hold", (), SideEffect.POLICY_INTENT, True),
        ToolSpec("control.takeover", (), SideEffect.OPERATOR_GATED, True),
        ToolSpec("control.handback", (), SideEffect.OPERATOR_GATED, True),
        ToolSpec("kinematics.fk", ("kinematics.fk",), SideEffect.UNAVAILABLE, False),
        ToolSpec("kinematics.ik", ("kinematics.ik",), SideEffect.UNAVAILABLE, False),
        ToolSpec("control.cartesian", ("control.cartesian",), SideEffect.UNAVAILABLE, True),
        ToolSpec("perception.point_base.high", ("observe.point_base.high",), SideEffect.UNAVAILABLE, False),
        ToolSpec("perception.point_base.wrist", ("observe.point_base.wrist",), SideEffect.UNAVAILABLE, False),
    ))
