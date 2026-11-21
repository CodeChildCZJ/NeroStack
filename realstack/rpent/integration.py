"""Composition helpers that keep RPent outside realstack hardware ownership."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable, Mapping

import numpy as np

from realstack.core.clock import Clock

from .capabilities import CapabilitySnapshot
from .contracts import AbsoluteJointChunk, EnvState, MutationContext
from .policy_adapter import IntentToken, PolicyIntentAdapter
from .primitives import LoomArmBackend
from .robot_spec import RobotSpec, nero_robot_spec
from .runtime import RPentRuntime
from .state_builder import SnapshotProvider, StateBuilder
from .upstream import NeroEnvFacade, nero_env_runtime_contract
from .vla import VLAOrchestrator


@dataclass(frozen=True)
class RPentCompositionCallbacks:
    """Realstack-owned ports required by the RPent adapter.

    Implementations may close over SensorHub, PolicySource, Arbiter, SafetyChain,
    watchdog, and the dispatcher. They must not expose a driver object here.
    """

    submit_chunk: Callable[[AbsoluteJointChunk, IntentToken], object]
    cancel_pending: Callable[[str], None]
    request_hold: Callable[[str], None]
    request_home: Callable[[], object]
    request_recover: Callable[[], object]
    get_capabilities: Callable[[], CapabilitySnapshot]
    snapshot_provider: SnapshotProvider
    request_context: Callable[[], MutationContext]
    task_language: Callable[[], str]
    camera_meta: Callable[[str], Mapping[str, Any]]
    render_camera: Callable[[str, bool], Any]
    observation_mapper: Callable[[EnvState], tuple[dict[str, Any], dict[str, Any]]]
    resolve_step_result: Callable[[object, bool], object]

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "snapshot_provider":
                if not callable(getattr(value, "capture_runtime_view", None)):
                    raise TypeError("snapshot_provider must implement capture_runtime_view()")
            elif not callable(value):
                raise TypeError(f"{item.name} must be callable")


@dataclass(frozen=True)
class RPentComposition:
    spec: RobotSpec
    adapter: PolicyIntentAdapter
    runtime: RPentRuntime
    state_builder: StateBuilder
    facade: NeroEnvFacade

    def control_tick(self) -> bool:
        """Poll lease expiry on the composition worker, outside the control loop."""
        return self.runtime.control_tick()


def build_nero_rpent(
    *,
    clock: Clock,
    callbacks: RPentCompositionCallbacks,
    joint_limits_rad: np.ndarray,
    task_id: str,
    max_episode_steps: int,
    seed: int = 0,
    robot_id: str = "nero",
    vla_orchestrator: VLAOrchestrator | None = None,
    configure_vla: Callable[[PolicyIntentAdapter], VLAOrchestrator] | None = None,
    loom_backend: LoomArmBackend | None = None,
    loom_artifact_builder: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> RPentComposition:
    if loom_backend is not None and loom_backend.clock is not clock:
        raise ValueError("Loom backend, ControlLoop and Runtime must share one Clock instance")
    limits = np.asarray(joint_limits_rad, dtype=np.float64)
    if limits.shape != (7, 2) or not np.all(np.isfinite(limits)) or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("joint_limits_rad must be finite [7,2] lower/upper bounds")
    spec = nero_robot_spec(
        robot_id,
        joint_limits_rad=tuple((float(row[0]), float(row[1])) for row in limits),
    )
    adapter = PolicyIntentAdapter(callbacks.submit_chunk, callbacks.cancel_pending)
    if vla_orchestrator is not None and configure_vla is not None:
        raise ValueError("provide either vla_orchestrator or configure_vla, not both")
    if configure_vla is not None:
        vla_orchestrator = configure_vla(adapter)
    if vla_orchestrator is not None and vla_orchestrator.adapter is not adapter:
        raise ValueError("VLA orchestrator must share the RPent composition adapter")
    def request_hold(reason: str) -> None:
        try:
            callbacks.request_hold(reason)
        finally:
            if loom_backend is not None:
                loom_backend.request_stop(reason)

    runtime = RPentRuntime(
        clock,
        adapter,
        request_hold,
        callbacks.request_home,
        callbacks.request_recover,
        callbacks.get_capabilities,
    )
    state_builder = StateBuilder(callbacks.snapshot_provider)
    metadata = nero_env_runtime_contract(
        spec,
        task_id=task_id,
        seed=seed,
        max_episode_steps=max_episode_steps,
    )
    facade_type = NeroEnvFacade
    facade_options = {}
    if loom_backend is not None:
        from .loom import LoomNeroEnvFacade

        facade_type = LoomNeroEnvFacade
        facade_options["arm_backend"] = loom_backend
        facade_options["artifact_builder"] = loom_artifact_builder
    facade = facade_type(
        spec,
        runtime,
        state_builder,
        callbacks.request_context,
        callbacks.task_language,
        callbacks.camera_meta,
        callbacks.render_camera,
        callbacks.observation_mapper,
        callbacks.resolve_step_result,
        metadata,
        vla_orchestrator,
        **facade_options,
    )
    return RPentComposition(spec, adapter, runtime, state_builder, facade)
