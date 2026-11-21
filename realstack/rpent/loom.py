"""Optional Loom facade; the composition root explicitly supplies the backend."""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np

from .errors import ErrorCode, RPentError
from .primitives import LoomArmBackend
from .upstream import NeroEnvFacade

LOOM_ENV_EXTENSION = "nero.loom.env.v1"


def _unavailable(reason: str) -> dict[str, Any]:
    return {"ok": False, "state": "UNAVAILABLE", "reason": reason}


def _vector3(value: Any) -> list[float]:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise RPentError(ErrorCode.INVALID_ARGUMENT, "delta must be a finite three-vector") from error
    if array.shape != (3,) or not np.isfinite(array).all():
        raise RPentError(ErrorCode.INVALID_ARGUMENT, "delta must be a finite three-vector")
    return array.tolist()


class LoomNeroEnvFacade(NeroEnvFacade):
    """Add Loom operations without changing the frozen upstream method map."""

    def __init__(
        self, *args: Any, arm_backend: LoomArmBackend | None = None,
        artifact_builder: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        if arm_backend is not None and arm_backend.clock is not self.runtime.clock:
            raise ValueError("Loom backend and Runtime must share one Clock instance")
        if artifact_builder is not None and not callable(artifact_builder):
            raise TypeError("artifact_builder must be callable")
        self.arm_backend = arm_backend
        self.artifact_builder = artifact_builder
        self.env_metadata = {
            **self.env_metadata,
            "extensions": {**self.env_metadata.get("extensions", {}), "loom_nero": LOOM_ENV_EXTENSION},
        }

    def method_table(self) -> dict:
        return {
            **super().method_table(),
            "env.get_robot_state": self.get_robot_state,
            "env.move_delta": self.move_delta,
            "env.rotate_delta": self.rotate_delta,
            "env.set_gripper": self.set_gripper,
            "env.recover_joint_posture": self.recover_joint_posture,
        }

    def observe(self) -> tuple[dict[str, Any], dict[str, Any]]:
        observation, info = super().observe()
        observation = dict(observation)
        observation.pop("loom_artifacts", None)
        views = observation.get("views", {})
        if self.artifact_builder is None:
            info["loom_artifacts_state"] = _unavailable("loom_artifact_builder_not_configured")
        elif all(name in views for name in ("cam_high", "cam_wrist")):
            try:
                artifacts = self.artifact_builder(views)
                if not isinstance(artifacts, Mapping):
                    raise TypeError("artifact_builder must return a mapping")
            except Exception as error:
                info["loom_artifacts_state"] = _unavailable(
                    f"loom_artifact_builder_failed:{type(error).__name__}"
                )
            else:
                observation["loom_artifacts"] = artifacts
                info["loom_artifacts_state"] = {"state": "OK"}
        else:
            info["loom_artifacts_state"] = _unavailable("complete_camera_views_missing")
        return observation, info

    def get_robot_state(self) -> dict:
        if self.arm_backend is None:
            return _unavailable("loom_arm_backend_not_connected")
        return dict(self.arm_backend.get_robot_state())

    def _motion(self, method: str, arguments: Mapping, *, expected_episode_id: str, mutation: Any, capability: str) -> object:
        context = self._mutation_context(mutation)
        if self.arm_backend is None:
            return _unavailable("loom_arm_backend_not_connected")
        return self.runtime.execute_primitive(
            context, method=method, arguments=arguments,
            expected_episode_id=expected_episode_id, capability=capability,
            operation=lambda guard: getattr(self.arm_backend, method)(**arguments, guard=guard),
        )

    def move_delta(self, delta_xyz: Any, *, frame: str = "base", expected_episode_id: str, mutation: Any = None) -> object:
        if frame != "base":
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "move_delta frame must be base")
        return self._motion(
            "move_delta", {"delta_xyz": _vector3(delta_xyz), "frame": frame},
            expected_episode_id=expected_episode_id, mutation=mutation, capability="control.cartesian",
        )

    def rotate_delta(self, delta_rpy: Any, *, frame: str = "base", expected_episode_id: str, mutation: Any = None) -> object:
        if frame != "base":
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "rotate_delta frame must be base")
        return self._motion(
            "rotate_delta", {"delta_rpy": _vector3(delta_rpy), "frame": frame},
            expected_episode_id=expected_episode_id, mutation=mutation, capability="control.cartesian",
        )

    def set_gripper(self, *, open: bool, expected_episode_id: str, mutation: Any = None) -> object:
        if type(open) is not bool:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "open must be a boolean")
        return self._motion(
            "set_gripper", {"open": open}, expected_episode_id=expected_episode_id,
            mutation=mutation, capability="control.gripper",
        )

    def recover_joint_posture(self, *, expected_episode_id: str, mutation: Any = None) -> object:
        return self._motion(
            "recover_joint_posture", {}, expected_episode_id=expected_episode_id,
            mutation=mutation, capability="control.joint_absolute",
        )

    def request_stop(self, *, mutation: Any = None) -> dict:
        """Any caller can request HOLD, including after losing its write lease."""
        self.runtime.hold("loom_request_stop")
        return {"stop_requested": True, "hold_confirmed": False}
