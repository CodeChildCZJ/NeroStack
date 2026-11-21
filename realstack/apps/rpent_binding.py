"""Production composition wiring for RPent without starting hardware or services."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import threading
from typing import Any, Callable, Mapping

import numpy as np

from realstack.core.clock import Clock
from realstack.config.schema import decoupled_action_hz
from realstack.core.types import Source
from realstack.policy.loop import ControlLoop
from realstack.policy.isolated_source import IsolatedSource
from realstack.rpent.http_transport import NeroHttpRpcServer
from realstack.rpent.integration import (
    RPentComposition,
    RPentCompositionCallbacks,
    build_nero_rpent,
)
from realstack.rpent.openpi_provider import build_nero_openpi_orchestrator
from realstack.rpent.policy_adapter import PolicyIntentAdapter
from realstack.rpent.primitives import LoomArmBackend
from realstack.rpent.vla import PendingOperation

from .rpent_intent_source import RPentIntentSource, bind_execution
from .rpent_execution import RPentExecutionMonitor
from .rpent_intervention import RPentInterventionSource


@dataclass
class NeroRPentBinding:
    """Own the installed RPent source and lazily started HTTP transport."""

    loop: ControlLoop
    source: RPentIntentSource
    composition: RPentComposition
    server_address: tuple[str, int]
    _previous_source: object | None
    _installed_source: object
    _previous_intervention: object
    intervention: RPentInterventionSource
    monitor: RPentExecutionMonitor
    _server: NeroHttpRpcServer | None = field(default=None, init=False)
    _server_thread: threading.Thread | None = field(default=None, init=False)
    _closed: bool = field(default=False, init=False)
    _worker_stop: threading.Event = field(default_factory=threading.Event, init=False)
    _worker: threading.Thread | None = field(default=None, init=False)
    worker_error: str | None = field(default=None, init=False)

    @property
    def server(self) -> NeroHttpRpcServer | None:
        return self._server

    def start_server(self) -> tuple[str, int]:
        """Start HTTP only on an explicit composition-root request."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("RPent HTTP server must be started from the main thread")
        if self._closed:
            raise RuntimeError("RPent binding is closed")
        if self._server is not None:
            return self._server.server_address
        self.start_background()
        server = NeroHttpRpcServer(self.server_address, self.composition.facade)
        thread = threading.Thread(
            target=server.serve_forever,
            name="nero-rpent-http",
            daemon=True,
        )
        try:
            thread.start()
        except BaseException:
            server.server_close()
            raise
        self._server = server
        self._server_thread = thread
        return server.server_address

    def poll_once(self) -> None:
        """Manual offline pump, or the binding worker; never a loop hook."""
        if self._closed:
            raise RuntimeError("RPent binding is closed")
        if self._worker is not None and threading.current_thread() is not self._worker:
            raise RuntimeError("RPent receipt consumer is already running")
        self.composition.control_tick()
        self.monitor.poll()

    def start_background(self) -> None:
        if self._closed or self.worker_error is not None:
            raise RuntimeError("RPent binding cannot start")
        if self._worker is not None:
            return

        def run():
            try:
                while not self._worker_stop.is_set():
                    self.poll_once()
                    self._worker_stop.wait(0.005)
            except Exception as exc:
                if self._worker_stop.is_set():
                    return
                self.worker_error = repr(exc)
                self.source.close()
                self.intervention.request_hold("receipt_worker_failed")

        self._worker = threading.Thread(target=run, name="nero-rpent-receipts", daemon=True)
        self._worker.start()

    def close(self) -> None:
        if self._closed:
            return
        self._worker_stop.set()
        self._closed = True
        self.intervention.request_hold("shutdown")
        self.source.close()
        if self._worker is not None:
            self._worker.join(timeout=0.5)
        # Keep the closed source installed until an explicit safe detach. It
        # returns STARVED, so closing cannot resume the previous policy.
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            if self._server_thread is not None:
                self._server_thread.join(timeout=2.0)

    def detach(self) -> None:
        """Restore the previous ports only after closing in HOLD or FAULT."""
        if not self._closed or self.loop.parts.safety_state.mode.value.lower() == "running":
            raise RuntimeError("RPent detach requires a closed binding and HOLD or FAULT")
        if self._worker is not None and self._worker.is_alive():
            raise RuntimeError("RPent receipt worker has not stopped")
        if self.loop.parts.arbiter.sources.get(Source.POLICY) is self._installed_source:
            if self._previous_source is not None:
                self._previous_source.reset()
            if self._previous_source is None:
                self.loop.parts.arbiter.sources.pop(Source.POLICY, None)
            else:
                self.loop.parts.arbiter.sources[Source.POLICY] = self._previous_source
        if self.loop.parts.intervention is self.intervention:
            self.loop.parts.intervention = self._previous_intervention

    def __enter__(self) -> "NeroRPentBinding":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        del exc_type, exc, traceback
        self.close()


def build_nero_rpent_binding(
    *,
    loop: ControlLoop,
    clock: Clock,
    configure_callbacks: Callable[[RPentIntentSource], RPentCompositionCallbacks],
    joint_limits_rad: np.ndarray,
    task_id: str,
    max_episode_steps: int,
    capture_observation: Callable[[], Mapping[str, Any]],
    submit_wire_inference: Callable[[Mapping[str, Any]], PendingOperation[Any]],
    check_start_precondition: Callable[[str], bool],
    server_metadata: Mapping[str, Any] | None = None,
    server_address: tuple[str, int] = ("127.0.0.1", 0),
    seed: int = 0,
    robot_id: str = "nero",
    loom_backend: LoomArmBackend | None = None,
) -> NeroRPentBinding:
    """Wire RPent into an existing loop; the caller decides when either one runs."""
    if clock is not loop.clock:
        raise ValueError("RPent binding clock must be the control-loop clock")
    if abs(float(loop.profile.control.hz) - 30.0) > 1e-9:
        raise ValueError("NERO RPent requires a 30 Hz control loop")
    action_hz = decoupled_action_hz(loop.profile)
    if action_hz is not None and abs(action_hz - 30.0) > 1e-9:
        raise ValueError("NERO RPent requires a 30 Hz policy action rate")
    if not callable(getattr(loop.parts.motion, "bind_receipts", None)):
        raise ValueError("NERO RPent requires a motion backend with execution receipts")
    if loop.parts.safety_state.mode.value.lower() not in ("hold", "fault"):
        raise ValueError("RPent attach requires HOLD or FAULT")
    source = RPentIntentSource()
    try:
        callbacks = configure_callbacks(source)
    except BaseException:
        source.close()
        raise
    if (
        getattr(callbacks.submit_chunk, "__self__", None) is not source
        or getattr(callbacks.submit_chunk, "__func__", None) is not RPentIntentSource.submit
        or getattr(callbacks.cancel_pending, "__self__", None) is not source
        or getattr(callbacks.cancel_pending, "__func__", None) is not RPentIntentSource.cancel_pending
    ):
        source.close()
        raise ValueError("RPent callbacks must use the binding intent source")

    previous_source = loop.parts.arbiter.sources.get(Source.POLICY)
    previous_intervention = loop.parts.intervention
    intervention = RPentInterventionSource(previous_intervention, clock)
    callbacks = replace(callbacks, request_hold=intervention.request_hold)

    def configure_vla(adapter: PolicyIntentAdapter):
        return build_nero_openpi_orchestrator(
            clock=clock,
            adapter=adapter,
            capture_observation=capture_observation,
            submit_wire_inference=submit_wire_inference,
            submit_execution=bind_execution,
            check_start_precondition=check_start_precondition,
            server_metadata=server_metadata,
        )

    try:
        artifact_builder = None
        if loom_backend is not None:
            from realstack.perception.nero_loom_geometry import loom_observation_artifacts

            artifact_builder = loom_observation_artifacts
        composition = build_nero_rpent(
            clock=clock,
            callbacks=callbacks,
            joint_limits_rad=joint_limits_rad,
            task_id=task_id,
            max_episode_steps=max_episode_steps,
            seed=seed,
            robot_id=robot_id,
            configure_vla=configure_vla,
            loom_backend=loom_backend,
            loom_artifact_builder=artifact_builder,
        )
    except BaseException:
        source.close()
        if previous_source is None:
            loop.parts.arbiter.sources.pop(Source.POLICY, None)
        else:
            loop.parts.arbiter.sources[Source.POLICY] = previous_source
        raise
    installed = IsolatedSource(source, sink=loop.parts.sink, clock=clock, warn_ms=1.0)
    monitor = RPentExecutionMonitor(loop, source, clock, composition.runtime.hold)
    if loop.parts.safety_state.mode.value.lower() not in ("hold", "fault"):
        source.close()
        raise ValueError("RPent attach requires HOLD or FAULT")
    loop.parts.arbiter.sources[Source.POLICY] = installed
    loop.parts.intervention = intervention
    return NeroRPentBinding(
        loop,
        source,
        composition,
        server_address,
        previous_source,
        installed,
        previous_intervention,
        intervention,
        monitor,
    )
