"""Budgeted VLA orchestration over cancel-aware realstack operations."""
from __future__ import annotations

from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Callable, Generic, Mapping, Protocol, TypeVar, Any

import numpy as np

from realstack.core.clock import Clock

from .contracts import (
    NERO_VLA_EXECUTION_HORIZON,
    NERO_VLA_MODEL_HORIZON,
    VLAActRequest,
    VLAResultStatus,
)
from .errors import ErrorCode, RPentError
from .policy_adapter import PolicyIntentAdapter

T = TypeVar("T")


class PendingOperation(Protocol, Generic[T]):
    """Implemented by the existing realstack dispatcher/worker, never the control loop."""

    def result(self, timeout_s: float) -> T: ...
    def cancel(self) -> None: ...


@dataclass(frozen=True)
class VLAStepTrace:
    request_index: int
    observation_ref: str
    action_id: str
    executed_ticks: int
    result: str


@dataclass(frozen=True)
class VLAActResult:
    status: VLAResultStatus
    traces: tuple[VLAStepTrace, ...]
    executed_ticks: int
    reason: str | None = None


class VLAOrchestrator:
    def __init__(
        self,
        clock: Clock,
        adapter: PolicyIntentAdapter,
        capture_observation: Callable[[], Mapping[str, Any]],
        submit_inference: Callable[[Mapping[str, Any], str], PendingOperation[np.ndarray]],
        submit_execution: Callable[[object, int, float], PendingOperation[Mapping[str, Any]]],
        check_start_precondition: Callable[[str], bool],
    ) -> None:
        self.clock = clock
        self.adapter = adapter
        self.capture_observation = capture_observation
        self.submit_inference = submit_inference
        self.submit_execution = submit_execution
        self.check_start_precondition = check_start_precondition

    def run(
        self,
        request: VLAActRequest,
        *,
        validate_continuing: Callable[[], None] = lambda: None,
        safe_hold: Callable[[str], None] | None = None,
    ) -> VLAActResult:
        if safe_hold is None:
            def safe_hold(reason: str) -> None:
                self.adapter.on_hold()
        if not self.check_start_precondition(request.start_precondition):
            raise RPentError(ErrorCode.INVALID_STATE, f"VLA start precondition {request.start_precondition} is not satisfied")
        deadline = min(request.mutation.deadline_monotonic_s, self.clock.now() + request.execution_deadline_s)
        traces: list[VLAStepTrace] = []
        executed = 0
        request_index = 0
        pending: PendingOperation[Any] | None = None
        authority_generation = self.adapter.generation
        try:
            while executed < request.step_budget and executed < request.episode_budget_limit:
                validate_continuing()
                remaining_time = deadline - self.clock.now()
                if remaining_time <= 0:
                    safe_hold("vla_execution_deadline")
                    return VLAActResult(VLAResultStatus.CANCELLED, tuple(traces), executed, "execution_deadline")
                observation = self.capture_observation()
                validate_continuing()
                if not observation.get("fresh", False):
                    safe_hold("vla_observation_stale")
                    return VLAActResult(VLAResultStatus.OBSERVATION_STALE, tuple(traces), executed, "observation_stale")
                observation_ref = str(observation["observation_ref"])
                pending = self.submit_inference(observation, request.task_text)
                try:
                    inference_timeout_s = (
                        request.first_inference_timeout_s
                        if request_index == 0
                        else request.inference_timeout_s
                    )
                    actions = pending.result(min(inference_timeout_s, remaining_time))
                except (TimeoutError, FutureTimeout):
                    pending.cancel()
                    pending = None
                    safe_hold("vla_policy_timeout")
                    return VLAActResult(VLAResultStatus.POLICY_TIMEOUT, tuple(traces), executed, "policy_timeout")
                pending = None
                validate_continuing()
                remaining = min(request.step_budget, request.episode_budget_limit) - executed
                action_id = f"{request.mutation.request_id}:{request_index}"
                model_actions = np.asarray(actions, dtype=np.float64)
                expected_shape = (NERO_VLA_MODEL_HORIZON, 8)
                if model_actions.shape != expected_shape:
                    raise RPentError(
                        ErrorCode.INVALID_ARGUMENT,
                        f"policy output must have shape {expected_shape}, got {model_actions.shape}",
                    )
                if not np.all(np.isfinite(model_actions)):
                    raise RPentError(ErrorCode.INVALID_ARGUMENT, "policy output contains non-finite values")
                if np.any(model_actions[:, 7] < 0.0) or np.any(model_actions[:, 7] > 1.0):
                    raise RPentError(ErrorCode.INVALID_ARGUMENT, "policy gripper output must be in [0,1]")
                execute_ticks = min(remaining, NERO_VLA_EXECUTION_HORIZON)
                chunk = self.adapter.from_model_actions(
                    model_actions[:execute_ticks],
                    action_id=action_id,
                    source_observation_seq=observation.get("sequence"),
                )
                token, submission = self.adapter.submit(
                    chunk, expected_generation=authority_generation
                )
                pending = self.submit_execution(submission, execute_ticks, deadline)
                try:
                    outcome = pending.result(max(0.0, deadline - self.clock.now()))
                except (TimeoutError, FutureTimeout):
                    pending.cancel()
                    pending = None
                    safe_hold("vla_execution_deadline")
                    return VLAActResult(VLAResultStatus.HELD, tuple(traces), executed, "execution_timeout")
                pending = None
                validate_continuing()
                try:
                    self.adapter.assert_current(token)
                except RPentError:
                    reason = self.adapter.last_invalidation_reason
                    status = {"takeover": VLAResultStatus.TAKEN_OVER, "hold": VLAResultStatus.HELD, "handback_requires_fresh_chunk": VLAResultStatus.HELD, "fault": VLAResultStatus.FAULTED}.get(reason, VLAResultStatus.CANCELLED)
                    return VLAActResult(status, tuple(traces), executed, reason)
                count = int(outcome.get("executed_ticks", 0))
                if count < 0 or count > len(chunk.positions_rad):
                    raise RPentError(ErrorCode.INTERNAL, "executor reported an invalid tick count")
                executed += count
                result = str(outcome.get("status", "COMPLETED"))
                traces.append(VLAStepTrace(request_index, observation_ref, action_id, count, result))
                if result != "COMPLETED":
                    status = VLAResultStatus[result] if result in VLAResultStatus.__members__ else VLAResultStatus.CANCELLED
                    if status in (VLAResultStatus.HELD, VLAResultStatus.FAULTED, VLAResultStatus.CANCELLED):
                        safe_hold(f"vla_{result.lower()}")
                    return VLAActResult(status, tuple(traces), executed, result)
                if count == 0:
                    safe_hold("vla_zero_progress")
                    return VLAActResult(VLAResultStatus.HELD, tuple(traces), executed, "zero_progress")
                request_index += 1
        except RPentError as error:
            if error.code in (ErrorCode.LEASE_EXPIRED, ErrorCode.STALE_FENCING_TOKEN):
                safe_hold("vla_control_revoked")
                return VLAActResult(VLAResultStatus.HELD, tuple(traces), executed, error.code.value)
            safe_hold("vla_contract_error")
            raise
        except Exception as error:
            safe_hold("vla_internal_error")
            raise RPentError(ErrorCode.INTERNAL, "VLA orchestration failed") from error
        finally:
            if pending is not None:
                pending.cancel()
        return VLAActResult(VLAResultStatus.COMPLETED if executed < request.episode_budget_limit else VLAResultStatus.BUDGET_EXHAUSTED, tuple(traces), executed)
