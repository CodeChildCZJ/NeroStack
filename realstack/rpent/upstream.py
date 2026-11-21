"""Fail-closed facade for the verified RPent b96cbc1 environment surface.

RPent request dispatch binds a complete MutationContext before a mutating call.
The existing realstack composition root owns SensorHub, Arbiter, SafetyChain,
watchdog, execution, and conversion from snapshot artifact refs to wire arrays.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Any

import numpy as np

from .contracts import AbsoluteJointChunk, EnvState, MutationContext, NERO_GRIPPER_MAX_M, ResetMode, ResetRequest, VLAActRequest
from .errors import ErrorCode, RPentError
from .robot_spec import RobotSpec
from .runtime import RPentRuntime
from .state_builder import StateBuilder
from .vla import VLAOrchestrator


@dataclass(frozen=True)
class UpstreamMethodMap:
    get_env_meta: str = "env.get_env_meta"
    get_action_spec: str = "env.get_action_spec"
    reset: str = "env.reset"
    step: str = "env.step"
    chunk_step: str = "env.chunk_step"
    get_task_language: str = "env.get_task_language"
    get_camera_meta: str = "env.get_camera_meta"
    render_camera: str = "env.render_camera"
    observe: str = "env.observe"
    capabilities: str = "robot.capabilities"
    read_control_state: str = "env.read_control_state"
    control_step: str = "env.control_step"
    request_stop: str = "env.request_stop"
    reset_to_configured_qpos: str = "env.reset_to_configured_qpos"
    recover_up: str = "env.recover_up"
    release_gripper: str = "env.release_gripper"
    plan_arm_path: str = "env.plan_arm_path"
    vla_act: str = "env.vla_act"
    acquire: str = "env.acquire"
    heartbeat: str = "env.heartbeat"
    release: str = "env.release"


def nero_action_spec(spec: RobotSpec) -> dict[str, dict[str, Any]]:
    """Return the shape expected by RPent's box_action_spec/validate_action path."""
    return {
        "qpos": {
            "description": (
                "NERO absolute waypoint: seven joint targets in radians, then "
                "gripper normalized to [0,1] (0 closed, 1 = 0.076 m open)."
            ),
            "low": [joint.minimum_rad for joint in spec.joint_specs] + [0.0],
            "high": [joint.maximum_rad for joint in spec.joint_specs] + [1.0],
        }
    }


def nero_env_runtime_contract(
    spec: RobotSpec,
    *,
    task_id: str,
    seed: int = 0,
    max_episode_steps: int,
    capability_contract_revision: str = "nero.rpent.capabilities.v1",
) -> dict[str, Any]:
    """Single source for the exact server/client metadata equality check."""
    if not task_id or max_episode_steps <= 0:
        raise RPentError(ErrorCode.INVALID_ARGUMENT, "task_id and positive max_episode_steps are required")
    return {
        "runtime": "nero_real_env",
        "task_id": task_id,
        "seed": int(seed),
        "seed_mode": "label_only",
        "schema_version": spec.schema_version,
        "action_layouts": ["qpos8"],
        "execution": {
            "reset": True,
            "step": True,
            "chunk_step": True,
            "action_layouts": ["qpos8"],
            "chunk_step_all_frames": True,
            "step_limit": int(max_episode_steps),
            "control_hz": spec.control_rate_hz,
            "model_horizon": 10,
            "execution_horizon": 8,
        },
        "extensions": {
            "render_camera": {
                "camera_names": [camera.name for camera in spec.cameras],
                "metric_depth": True,
            },
            "get_camera_meta": True,
            "get_task_language": True,
            "plan_arm_path": False,
            "observe": True,
            "request_stop": True,
            "capabilities": {
                "schema": capability_contract_revision,
                "dynamic_method": "robot.capabilities",
            },
            "lease_fencing": True,
            "idempotency": True,
            "loom_events": "nero.loom.event.v1",
        },
    }


def _validate_observation_pair(value: object) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "observation mapper must return (obs, info)")
    obs, info = value
    if not isinstance(obs, Mapping) or not isinstance(info, Mapping):
        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "obs and info must be mappings")
    if set(("frames", "state", "views", "snapshot_id")) - set(obs):
        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "obs is missing frames/state/views/snapshot_id")
    state = obs.get("state")
    joint_position = state.get("joint_position") if isinstance(state, Mapping) else None
    qpos = np.asarray(joint_position, dtype=np.float64)
    if qpos.shape != (8,) or not np.all(np.isfinite(qpos)) or not 0.0 <= qpos[7] <= 1.0:
        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "obs.state.joint_position must be finite qpos8")
    return dict(obs), dict(info)


def _validate_gym_result(value: object, *, return_all_frames: bool) -> tuple[Any, float, bool, bool, dict[str, Any]]:
    if not isinstance(value, tuple) or len(value) != 5:
        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "step/chunk_step must return (obs, reward, terminated, truncated, info)")
    obs, reward, terminated, truncated, info = value
    if return_all_frames:
        if not isinstance(obs, list) or not obs:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "return_all_frames requires a non-empty observation list")
        for item in obs:
            _validate_observation_pair((item, info))
    else:
        _validate_observation_pair((obs, info))
    if not np.isfinite(reward) or not isinstance(terminated, bool) or not isinstance(truncated, bool) or not isinstance(info, Mapping):
        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid gym result fields")
    requested = info.get("requested_actions")
    executed = info.get("executed_actions")
    if not isinstance(requested, int) or not isinstance(executed, int) or not 0 <= executed <= requested:
        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "info must contain valid requested_actions/executed_actions")
    return obs, float(reward), terminated, truncated, dict(info)


class NeroEnvFacade:
    def __init__(
        self,
        spec: RobotSpec,
        runtime: RPentRuntime,
        state_builder: StateBuilder,
        request_context: Callable[[], MutationContext],
        task_language: Callable[[], str],
        camera_meta: Callable[[str], Mapping[str, Any]],
        render_camera: Callable[[str, bool], Any],
        observation_mapper: Callable[[EnvState], tuple[dict[str, Any], dict[str, Any]]],
        resolve_step_result: Callable[[object, bool], object],
        env_metadata: Mapping[str, Any],
        vla_orchestrator: VLAOrchestrator | None = None,
    ) -> None:
        self.spec = spec
        self.runtime = runtime
        self.state_builder = state_builder
        self.request_context = request_context
        self.task_language_provider = task_language
        self.camera_meta_provider = camera_meta
        self.render_camera_provider = render_camera
        self.observation_mapper = observation_mapper
        self.resolve_step_result = resolve_step_result
        self.env_metadata = dict(env_metadata)
        self.vla_orchestrator = vla_orchestrator
        self.methods = UpstreamMethodMap()

    def method_table(self) -> dict[str, Callable[..., Any]]:
        """Return the complete transport-neutral RPent wire method registry."""
        return {
            self.methods.get_env_meta: self.get_env_meta,
            self.methods.get_action_spec: self.get_action_spec,
            self.methods.reset: self.reset,
            self.methods.step: self.step,
            self.methods.chunk_step: self.chunk_step,
            self.methods.get_task_language: self.get_task_language,
            self.methods.get_camera_meta: self.get_camera_meta,
            self.methods.render_camera: self.render_camera,
            self.methods.observe: self.observe,
            self.methods.capabilities: self.capabilities,
            self.methods.read_control_state: self.read_control_state,
            self.methods.control_step: self.control_step,
            self.methods.request_stop: self.request_stop,
            self.methods.reset_to_configured_qpos: self.reset_to_configured_qpos,
            self.methods.recover_up: self.recover_up,
            self.methods.release_gripper: self.release_gripper,
            self.methods.plan_arm_path: self.plan_arm_path,
            self.methods.vla_act: self.vla_act,
            self.methods.acquire: self.acquire,
            self.methods.heartbeat: self.heartbeat,
            self.methods.release: self.release,
        }

    def _mutation_context(self, value: MutationContext | Mapping[str, Any] | None) -> MutationContext:
        if value is None:
            return self.request_context()
        if isinstance(value, MutationContext):
            return value
        if not isinstance(value, Mapping):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "mutation must be a mapping")
        try:
            return MutationContext(
                session_id=str(value["session_id"]),
                fencing_token=int(value["fencing_token"]),
                request_id=str(value["request_id"]),
                idempotency_key=str(value["idempotency_key"]),
                expected_env_revision=int(value["expected_env_revision"]),
                deadline_monotonic_s=float(value["deadline_monotonic_s"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "invalid mutation context") from exc

    def _lease_response(self, lease: Any) -> dict[str, Any]:
        return {
            "session_id": lease.session_id,
            "owner_id": lease.owner_id,
            "fencing_token": lease.fencing_token,
            "acquired_at_monotonic_s": lease.acquired_at_monotonic_s,
            "expires_at_monotonic_s": lease.expires_at_monotonic_s,
            "server_monotonic_s": self.runtime.clock.now(),
            "env_revision": self.runtime.state.revision,
        }

    def acquire(self, owner_id: str, session_id: str, *, ttl_s: float | None = None) -> dict[str, Any]:
        return self._lease_response(self.runtime.acquire(owner_id, session_id, ttl_s=ttl_s))

    def heartbeat(self, session_id: str, fencing_token: int, *, ttl_s: float | None = None) -> dict[str, Any]:
        return self._lease_response(
            self.runtime.heartbeat(session_id, fencing_token, ttl_s=ttl_s)
        )

    def release(self, session_id: str, fencing_token: int) -> dict[str, Any]:
        self.runtime.release(session_id, fencing_token)
        return {"released": True, "env_revision": self.runtime.state.revision}

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self.env_metadata)

    def get_action_spec(self) -> dict[str, dict[str, Any]]:
        return nero_action_spec(self.spec)

    def capabilities(self) -> Any:
        return self.runtime.get_capabilities()

    def observe(self) -> tuple[dict[str, Any], dict[str, Any]]:
        state = self.state_builder.build()
        obs, info = _validate_observation_pair(self.observation_mapper(state))
        runtime_state = self.runtime.state
        return obs, {
            **info,
            "env_revision": runtime_state.revision,
            "episode_status": {
                "episode_id": runtime_state.episode_id,
                "take_action_cnt": runtime_state.episode_step,
                "take_action_cnt_known": runtime_state.episode_step_known,
                "lifecycle": runtime_state.lifecycle.value,
            },
            "robot_state": {
                "qpos": obs["state"]["joint_position"],
                "eef_pose": None,
                "world_frame": "nero_base",
            },
            "commanded_qpos": None,
        }

    def read_control_state(self) -> tuple[dict[str, Any], dict[str, Any]]:
        state = self.state_builder.build(require_fresh=("joint_state",))
        runtime_state = self.runtime.state
        qpos = [*state.joint_position_rad, float(np.clip(state.gripper_opening_m / NERO_GRIPPER_MAX_M, 0.0, 1.0))]
        info = {
            "robot_state": {"qpos": qpos, "eef_pose": None, "world_frame": "nero_base"},
            "episode_status": {
                "episode_id": runtime_state.episode_id,
                "take_action_cnt": runtime_state.episode_step,
                "take_action_cnt_known": runtime_state.episode_step_known,
                "lifecycle": runtime_state.lifecycle.value,
            },
            "commanded_qpos": None,
            "gripper_opening_m": state.gripper_opening_m,
            "env_revision": runtime_state.revision,
        }
        return {"state": {"joint_position": qpos}}, info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
        mode: str = "LOGICAL",
        operator_ack_id: str | None = None,
        scene_checklist_ref: str | None = None,
        mutation: MutationContext | Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del seed, options
        try:
            reset_mode = ResetMode(mode)
        except ValueError as exc:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, f"unsupported reset mode {mode!r}") from exc
        self.runtime.reset(
            self._mutation_context(mutation),
            ResetRequest(reset_mode, operator_ack_id, scene_checklist_ref),
        )
        return self.observe()

    def step(self, action: np.ndarray, *, action_type: str = "qpos", expected_episode_id: str | None = None, mutation: MutationContext | Mapping[str, Any] | None = None) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        array = np.asarray(action)
        if array.shape not in ((8,), (1, 8)):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "step requires one qpos8 action")
        return self.chunk_step(array.reshape(1, 8), action_type=action_type, expected_episode_id=expected_episode_id, mutation=mutation)

    def chunk_step(
        self,
        actions: np.ndarray,
        *,
        action_type: str = "qpos",
        return_all_frames: bool = False,
        expected_episode_id: str | None = None,
        mutation: MutationContext | Mapping[str, Any] | None = None,
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if action_type != "qpos":
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "NERO accepts qpos actions only")
        array = np.asarray(actions, dtype=np.float64)
        if array.ndim == 1:
            array = array[None]
        if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != 8:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, f"qpos8 actions must be [N,8], got {array.shape}")
        if not np.all(np.isfinite(array)) or np.any(array[:, 7] < 0.0) or np.any(array[:, 7] > 1.0):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "qpos8 actions must be finite with gripper in [0,1]")
        context = self._mutation_context(mutation)
        state = self.runtime.state
        if expected_episode_id is not None and state.episode_id != expected_episode_id:
            raise RPentError(ErrorCode.STALE_REVISION, "expected_episode_id does not match the active episode")
        chunk = AbsoluteJointChunk(array[:, :7], array[:, 7] * 0.076, action_id=context.request_id)
        submission = self.runtime.step(context, chunk)
        result = self.resolve_step_result(submission, return_all_frames)
        validated = _validate_gym_result(result, return_all_frames=return_all_frames)
        observation, reward, terminated, truncated, info = validated
        executed = info["executed_actions"]
        self.runtime.note_step_result(context, executed)
        info["env_revision"] = self.runtime.state.revision
        episode_status = info.get("episode_status")
        if isinstance(episode_status, Mapping):
            info["episode_status"] = {
                **episode_status,
                "take_action_cnt": self.runtime.state.episode_step,
                "lifecycle": self.runtime.state.lifecycle.value,
            }
        return observation, reward, terminated, truncated, info

    def control_step(self, action: np.ndarray, *, expected_episode_id: str | None = None, mutation: MutationContext | Mapping[str, Any] | None = None) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        array = np.asarray(action)
        if array.shape not in ((8,), (1, 8)):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "control_step requires one qpos8 action")
        return self.chunk_step(array.reshape(1, 8), expected_episode_id=expected_episode_id, mutation=mutation)

    def get_task_language(self) -> str:
        return self.task_language_provider()

    def get_camera_meta(self, camera_name: str) -> Mapping[str, Any]:
        return self.camera_meta_provider(camera_name)

    def render_camera(self, camera_name: str, *, depth: bool = False) -> Any:
        return self.render_camera_provider(camera_name, depth)

    def vla_act(
        self,
        request: VLAActRequest | None = None,
        *,
        mutation: MutationContext | Mapping[str, Any] | None = None,
        task_text: str | None = None,
        policy_ref: str | None = None,
        step_budget: int | None = None,
        episode_budget_limit: int | None = None,
        inference_timeout_s: float = 10.0,
        first_inference_timeout_s: float = 30.0,
        execution_deadline_s: float = 120.0,
        start_precondition: str = "HOME_START_REQUIRED",
        executor_profile: str = "realstack",
    ) -> Any:
        if self.vla_orchestrator is None:
            raise RPentError(ErrorCode.POLICY_UNAVAILABLE, "VLA orchestrator is not configured")
        if request is None:
            request = VLAActRequest(
                mutation=self._mutation_context(mutation),
                task_text=task_text or "",
                policy_ref=policy_ref or "",
                step_budget=int(step_budget or 0),
                episode_budget_limit=int(episode_budget_limit or 0),
                inference_timeout_s=float(inference_timeout_s),
                first_inference_timeout_s=float(first_inference_timeout_s),
                execution_deadline_s=float(execution_deadline_s),
                start_precondition=start_precondition,
                executor_profile=executor_profile,
            )
        return self.runtime.vla_act(request, self.vla_orchestrator)

    def request_stop(
        self, *, mutation: MutationContext | Mapping[str, Any] | None = None
    ) -> dict[str, bool]:
        self.runtime.request_stop(self._mutation_context(mutation))
        # The injected callback requests HOLD; physical confirmation remains a realstack event.
        return {"stop_requested": True, "hold_confirmed": False}

    def plan_arm_path(self, arm: str, target_pose: Mapping[str, Any]) -> Any:
        raise RPentError(ErrorCode.CAPABILITY_UNAVAILABLE, "plan_arm_path is parked until validated FK, IK and TCP are available", details={"capability_id": "control.cartesian", "arm": arm})

    def recover_up(self, *args: Any, **kwargs: Any) -> Any:
        raise RPentError(ErrorCode.CAPABILITY_UNAVAILABLE, "recover_up is parked until the Cartesian firmware path is validated", details={"capability_id": "control.cartesian"})

    def reset_to_configured_qpos(self) -> Any:
        raise RPentError(ErrorCode.NEEDS_OPERATOR, "home reset requires a server-issued operator receipt", details={"reset_mode": "HOME"})

    def release_gripper(self, *args: Any, **kwargs: Any) -> Any:
        raise RPentError(ErrorCode.NEEDS_OPERATOR, "gripper release must use an operator-gated mutation request")
