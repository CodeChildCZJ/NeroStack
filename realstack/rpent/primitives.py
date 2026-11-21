"""Loom primitive callbacks over the existing validated intent path."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol

from realstack.core.clock import Clock

from .contracts import AbsoluteJointChunk

@dataclass(frozen=True)
class ExecGuard:
    """a7 backend contract: checked before each intent and between iterations."""

    authorized: Callable[[], str | None]
    deadline_monotonic_s: float
    request_id: str
    submit: Callable[[AbsoluteJointChunk], object]


class LoomArmBackend(Protocol):
    """The backend owns execution through realstack's existing intent source."""

    clock: Clock

    def get_robot_state(self) -> Mapping[str, Any]: ...

    def move_delta(self, delta_xyz: Any, *, frame: str, guard: ExecGuard) -> Mapping[str, Any]: ...

    def rotate_delta(self, delta_rpy: Any, *, frame: str, guard: ExecGuard) -> Mapping[str, Any]: ...

    def set_gripper(self, open: bool, *, guard: ExecGuard) -> Mapping[str, Any]: ...

    def recover_joint_posture(self, *, guard: ExecGuard) -> Mapping[str, Any]: ...

    def request_stop(self, reason: str) -> Mapping[str, Any]: ...
