"""Transport-neutral episode coordinator over callbacks owned by realstack."""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable, Mapping, Any

from realstack.core.clock import Clock

from .capabilities import CapabilitySnapshot
from .contracts import AbsoluteJointChunk, EnvLifecycle, MutationContext, ResetMode, ResetRequest, VLAActRequest
from .errors import ErrorCode, RPentError
from .lease import LeaseManager, SessionLease
from .operator import OperatorGate
from .policy_adapter import IntentToken, PolicyIntentAdapter
from .primitives import ExecGuard
from .vla import VLAActResult, VLAOrchestrator


@dataclass(frozen=True)
class RuntimeState:
    revision: int = 0
    lifecycle: EnvLifecycle = EnvLifecycle.CREATED
    episode_id: str | None = None
    episode_step: int = 0
    episode_step_known: bool = True


class RPentRuntime:
    """Lease-guarded intent coordinator; it never owns hardware or a control loop."""

    def __init__(
        self,
        clock: Clock,
        adapter: PolicyIntentAdapter,
        request_hold: Callable[[str], None],
        request_home: Callable[[], object],
        request_recover: Callable[[], object],
        get_capabilities: Callable[[], CapabilitySnapshot],
        operator_gate: OperatorGate | None = None,
    ) -> None:
        self.clock = clock
        self.adapter = adapter
        self.request_hold = request_hold
        self.request_home = request_home
        self.request_recover = request_recover
        self.get_capabilities = get_capabilities
        self.operator_gate = operator_gate if operator_gate is not None else OperatorGate(clock)
        self.state = RuntimeState()
        self._state_lock = threading.RLock()
        # Stateful RPC mutations are single-writer, while release/watchdog paths remain interruptible.
        self._mutation_lock = threading.Lock()
        self._step_execution_counts: dict[tuple[str, int, str], int] = {}
        self.leases = LeaseManager(clock, on_revoke=self._lease_revoked)

    def acquire(self, owner_id: str, session_id: str, *, ttl_s: float | None = None) -> SessionLease:
        # A new owner cannot overlap cleanup from a cancelled long-running mutation.
        with self._mutation_lock, self._state_lock:
            if self.state.lifecycle in (EnvLifecycle.FAULT, EnvLifecycle.CLOSED):
                raise RPentError(ErrorCode.INVALID_STATE, f"cannot acquire while runtime is {self.state.lifecycle.value}")
            lease = self.leases.acquire(owner_id, session_id, ttl_s=ttl_s)
            self._transition_locked(EnvLifecycle.ACQUIRED)
            return lease

    def release(self, session_id: str, fencing_token: int) -> None:
        self.leases.release(session_id, fencing_token)

    def heartbeat(
        self, session_id: str, fencing_token: int, *, ttl_s: float | None = None
    ) -> SessionLease:
        return self.leases.heartbeat(session_id, fencing_token, ttl_s=ttl_s)

    def control_tick(self) -> bool:
        """The composition worker polls expiry; revocation requests P2 HOLD."""
        return self.leases.tick()

    def reset(self, mutation: MutationContext, request: ResetRequest) -> object:
        payload = {
            "mode": request.mode.value,
            "operator_ack_id": request.operator_ack_id,
            "scene_checklist_ref": request.scene_checklist_ref,
        }

        def perform() -> object:
            with self._mutation_lock:
                with self._state_lock:
                    self._validate_revision_locked(mutation)
                    if request.mode is ResetMode.RECOVER and self.state.lifecycle is not EnvLifecycle.FAULT:
                        raise RPentError(ErrorCode.INVALID_STATE, "RECOVER is only valid from FAULT")
                    if request.mode is not ResetMode.RECOVER and self.state.lifecycle is EnvLifecycle.FAULT:
                        raise RPentError(ErrorCode.INVALID_STATE, "FAULT requires the dedicated RECOVER flow")
                    if request.mode is ResetMode.SCENE and not request.scene_checklist_ref:
                        raise RPentError(ErrorCode.NEEDS_OPERATOR, "SCENE reset requires a completed checklist reference")

                receipt = None
                if request.mode is not ResetMode.LOGICAL:
                    receipt = self.operator_gate.consume(
                        request.operator_ack_id,
                        session_id=mutation.session_id,
                        mode=request.mode,
                    )
                self._safe_revoke(f"reset:{request.mode.value}")
                reset_generation = self.adapter.generation
                if request.mode is ResetMode.LOGICAL:
                    result: object = {"logical_only": True}
                elif request.mode is ResetMode.HOME:
                    result = self.request_home()
                elif request.mode is ResetMode.SCENE:
                    assert receipt is not None
                    result = {
                        "operator_receipt_id": receipt.receipt_id,
                        "scene_reset_id": receipt.scene_reset_id,
                        "scene_checklist_ref": request.scene_checklist_ref,
                    }
                else:
                    result = self.request_recover()

                self.leases.validate_continuing(mutation)
                with self._state_lock:
                    if self.adapter.generation != reset_generation:
                        raise RPentError(ErrorCode.ACTION_REJECTED, "control authority changed during reset")
                    self.state = RuntimeState(
                        self.state.revision + 1,
                        EnvLifecycle.READY if request.mode is not ResetMode.RECOVER else EnvLifecycle.HOLD,
                        mutation.request_id,
                        0,
                    )
                return result

        return self.leases.execute_mutation(
            mutation, payload, env_revision=self._revision(), operation=perform
        )

    def step(self, mutation: MutationContext, chunk: AbsoluteJointChunk) -> object:
        payload: Mapping[str, Any] = {
            "action_id": chunk.action_id,
            "positions_rad": chunk.positions_rad.tolist(),
            "gripper_opening_m": chunk.gripper_opening_m.tolist(),
            "rate_hz": chunk.rate_hz,
        }

        def perform() -> object:
            with self._mutation_lock:
                with self._state_lock:
                    self._validate_revision_locked(mutation)
                    self._require_motion_state_locked()
                    self.get_capabilities().require("control.joint_absolute")
                    expected_generation = self.adapter.generation
                # Bind authority before the last lease check so release either rejects or cancels this chunk.
                self.leases.validate_continuing(mutation)
                token, result = self.adapter.submit(chunk, expected_generation=expected_generation)
                self.leases.validate_continuing(mutation)
                with self._state_lock:
                    self.adapter.assert_current(token)
                    # Submission changes revision; executed tick counts come only from realstack events.
                    self.state = RuntimeState(
                        self.state.revision + 1,
                        EnvLifecycle.RUNNING,
                        self.state.episode_id,
                        self.state.episode_step,
                        self.state.episode_step_known,
                    )
                return result

        return self.leases.execute_mutation(
            mutation, payload, env_revision=self._revision(), operation=perform
        )

    def execute_primitive(
        self,
        mutation: MutationContext,
        *,
        method: str,
        arguments: Mapping[str, Any],
        expected_episode_id: str,
        capability: str,
        operation: Callable[[ExecGuard], Mapping[str, Any]],
    ) -> object:
        """Bind a7's existing execution backend to business lease and generation.

        The backend keeps the only intent source and safety chain. This wrapper
        adds no chunk executor and never exposes a driver to the RPC thread.
        """
        if not isinstance(expected_episode_id, str) or not expected_episode_id:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "expected_episode_id is required")
        payload = {"primitive": method, "arguments": dict(arguments), "episode_id": expected_episode_id}

        def perform() -> object:
            if not self._mutation_lock.acquire(blocking=False):
                raise RPentError(ErrorCode.RESOURCE_BUSY, "another mutation is active")
            try:
                with self._state_lock:
                    self._validate_revision_locked(mutation)
                    self._require_motion_state_locked()
                    if self.state.episode_id != expected_episode_id:
                        raise RPentError(ErrorCode.STALE_REVISION, "primitive belongs to another episode")
                    self.get_capabilities().require(capability)
                    generation = self.adapter.generation
                active = True
                submission_attempted = False
                submitted_ticks = 0

                def check_current() -> None:
                    if not active:
                        raise RPentError(ErrorCode.ACTION_REJECTED, "primitive guard is closed")
                    self.leases.validate_continuing(mutation)
                    self.adapter.assert_current(IntentToken(generation, mutation.request_id))
                    with self._state_lock:
                        self._require_motion_state_locked()
                        if self.state.episode_id != expected_episode_id:
                            raise RPentError(ErrorCode.STALE_REVISION, "active episode changed")
                        self.get_capabilities().require(capability)

                def authorized() -> str | None:
                    try:
                        check_current()
                    except RPentError as error:
                        return {
                            ErrorCode.LEASE_EXPIRED: "lease_lost",
                            ErrorCode.STALE_FENCING_TOKEN: "fence_stale",
                            ErrorCode.STALE_REVISION: "episode_changed",
                        }.get(error.code, "authority_changed")
                    return None

                def submit(chunk: AbsoluteJointChunk) -> object:
                    nonlocal submission_attempted, submitted_ticks
                    if not isinstance(chunk, AbsoluteJointChunk):
                        raise RPentError(ErrorCode.INVALID_ARGUMENT, "guard.submit requires AbsoluteJointChunk")
                    check_current()
                    # Keep lock order state -> lease -> adapter; only enqueue in this scope.
                    with self._state_lock, self.leases.submission_scope(mutation) as lease:
                        def before_submit() -> None:
                            if not active:
                                raise RPentError(ErrorCode.ACTION_REJECTED, "primitive guard is closed")
                            self._require_motion_state_locked()
                            if self.state.episode_id != expected_episode_id:
                                raise RPentError(ErrorCode.STALE_REVISION, "active episode changed")
                            self.get_capabilities().require(capability)
                            if self.clock.now() >= min(lease.expires_at_monotonic_s, mutation.deadline_monotonic_s):
                                raise RPentError(ErrorCode.LEASE_EXPIRED, "lease or request deadline expired before submission")

                        submission_attempted = True
                        _, result = self.adapter.submit(
                            chunk, expected_generation=generation, before_submit=before_submit,
                        )
                    submitted_ticks += len(chunk.positions_rad)
                    return result

                try:
                    check_current()
                    guard = ExecGuard(authorized, mutation.deadline_monotonic_s, mutation.request_id, submit)
                    result = operation(guard)
                    if not isinstance(result, Mapping):
                        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "primitive backend must return a mapping")
                    executed = result.get("executed_ticks")
                    if executed is None:
                        if not result.get("executed_ticks_unknown_reason"):
                            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "unknown execution requires a reason")
                        self._mark_episode_step_unknown()
                        self.hold("primitive_execution_count_unknown")
                        result = {**result, "ok": False, "state": "FAILED"}
                    elif type(executed) is not int or not 0 <= executed <= submitted_ticks:
                        raise RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid measured primitive tick count")
                    elif executed:
                        self.note_executed(executed)
                    authority_lost = authorized()
                    if authority_lost is not None:
                        result = {**result, "ok": False, "state": "FAILED", "authority_lost": authority_lost}
                        self.hold(f"primitive_authority_lost:{authority_lost}")
                    elif executed:
                        with self._state_lock:
                            if self.adapter.generation == generation and self.state.lifecycle in (
                                EnvLifecycle.ACQUIRED, EnvLifecycle.READY, EnvLifecycle.RUNNING,
                            ):
                                self._transition_locked(EnvLifecycle.RUNNING)
                            else:
                                result = {**result, "ok": False, "state": "FAILED", "authority_lost": "authority_changed"}
                    return {**result, "env_revision": self._revision(), "episode_step_known": self.state.episode_step_known}
                except BaseException:
                    if submission_attempted:
                        self._mark_episode_step_unknown()
                    self.hold(f"primitive_failed:{method}")
                    raise
                finally:
                    active = False
            finally:
                self._mutation_lock.release()

        return self.leases.execute_mutation(
            mutation, payload, env_revision=self._revision(), operation=perform,
        )

    def note_executed(self, executed_ticks: int) -> None:
        if executed_ticks < 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "executed tick count cannot be negative")
        with self._state_lock:
            self._note_executed_locked(executed_ticks)

    def _mark_episode_step_unknown(self) -> None:
        with self._state_lock:
            self.state = RuntimeState(
                self.state.revision + 1, self.state.lifecycle,
                self.state.episode_id, self.state.episode_step, False,
            )

    def note_step_result(self, mutation: MutationContext, executed_ticks: int) -> bool:
        """Count a resolved step once across idempotent transport retries."""
        if executed_ticks < 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "executed tick count cannot be negative")
        key = (mutation.session_id, mutation.fencing_token, mutation.idempotency_key)
        with self._state_lock:
            previous = self._step_execution_counts.get(key)
            if previous is not None:
                if previous != executed_ticks:
                    raise RPentError(
                        ErrorCode.INTERNAL,
                        "idempotent step retry reported a different executed tick count",
                    )
                return False
            self._step_execution_counts[key] = executed_ticks
            self._note_executed_locked(executed_ticks)
            return True

    def _note_executed_locked(self, executed_ticks: int) -> None:
        self.state = RuntimeState(
            self.state.revision + 1,
            self.state.lifecycle,
            self.state.episode_id,
            self.state.episode_step + executed_ticks,
            self.state.episode_step_known,
        )

    def vla_act(self, request: VLAActRequest, orchestrator: VLAOrchestrator) -> VLAActResult:
        payload = {
            "task_text": request.task_text,
            "policy_ref": request.policy_ref,
            "step_budget": request.step_budget,
            "episode_budget_limit": request.episode_budget_limit,
            "inference_timeout_s": request.inference_timeout_s,
            "first_inference_timeout_s": request.first_inference_timeout_s,
            "execution_deadline_s": request.execution_deadline_s,
            "start_precondition": request.start_precondition,
            "executor_profile": request.executor_profile,
        }

        def perform() -> VLAActResult:
            with self._mutation_lock:
                with self._state_lock:
                    self._validate_revision_locked(request.mutation)
                    self._require_motion_state_locked()
                    self.get_capabilities().require("policy.vla_joint")
                result = orchestrator.run(
                    request,
                    validate_continuing=lambda: self.leases.validate_continuing(request.mutation),
                    safe_hold=self.hold,
                )
                if result.executed_ticks:
                    self.note_executed(result.executed_ticks)
                return result

        return self.leases.execute_mutation(
            request.mutation,
            payload,
            env_revision=self._revision(),
            operation=perform,
        )

    def request_stop(self, mutation: MutationContext) -> None:
        payload = {"reason": "upstream_request_stop"}

        def perform() -> None:
            self.hold("upstream_request_stop")

        self.leases.execute_mutation(
            mutation, payload, env_revision=self._revision(), operation=perform
        )

    def hold(self, reason: str) -> None:
        self._safe_revoke(reason)
        with self._state_lock:
            if self.state.lifecycle not in (EnvLifecycle.FAULT, EnvLifecycle.CLOSED):
                self._transition_locked(EnvLifecycle.HOLD)

    def takeover(self) -> None:
        self.adapter.on_takeover()
        self._transition(EnvLifecycle.HOLD)

    def handback(self) -> None:
        self.adapter.on_handback()
        self._transition(EnvLifecycle.HOLD)

    def fault(self, reason: str) -> None:
        self.adapter.on_fault()
        self.request_hold(reason)
        self._transition(EnvLifecycle.FAULT)

    def _lease_revoked(self, session_id: str, reason: str) -> None:
        self._safe_revoke(f"lease_{reason}:{session_id}")
        with self._state_lock:
            if self.state.lifecycle is not EnvLifecycle.FAULT:
                self._transition_locked(EnvLifecycle.HOLD)

    def _safe_revoke(self, reason: str) -> None:
        self.adapter.on_hold()
        self.request_hold(reason)

    def _revision(self) -> int:
        with self._state_lock:
            return self.state.revision

    def _validate_revision_locked(self, mutation: MutationContext) -> None:
        if mutation.expected_env_revision != self.state.revision:
            raise RPentError(
                ErrorCode.STALE_REVISION,
                "request was based on a stale environment state",
                details={"expected": mutation.expected_env_revision, "actual": self.state.revision},
            )

    def _require_motion_state_locked(self) -> None:
        if not self.state.episode_step_known:
            raise RPentError(ErrorCode.ACTION_REJECTED, "episode execution count is unknown; reset required")
        if self.state.lifecycle not in (EnvLifecycle.ACQUIRED, EnvLifecycle.READY, EnvLifecycle.RUNNING):
            raise RPentError(
                ErrorCode.INVALID_STATE,
                f"motion intent is forbidden while runtime is {self.state.lifecycle.value}",
            )

    def _transition(self, lifecycle: EnvLifecycle) -> None:
        with self._state_lock:
            self._transition_locked(lifecycle)

    def _transition_locked(self, lifecycle: EnvLifecycle) -> None:
        self.state = RuntimeState(
            self.state.revision + 1,
            lifecycle,
            self.state.episode_id,
            self.state.episode_step,
            self.state.episode_step_known,
        )
