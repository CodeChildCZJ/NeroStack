"""Cached RPent policy input; execution results arrive on the receipt worker."""
from __future__ import annotations

from concurrent.futures import TimeoutError as FutureTimeout
from collections import deque
import copy
from dataclasses import dataclass
import threading
from typing import Any, Callable

import numpy as np

from realstack.core.types import ExecutedStep, JointTarget, Source, TargetSample
from realstack.policy.sources import STARVED
from realstack.rpent.contracts import AbsoluteJointChunk, NERO_GRIPPER_MAX_M
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.policy_adapter import IntentToken


class ChunkExecution:
    """A future completed by a receipt consumer, never by next_target()."""

    def __init__(self, *, action_id: str, chunk_id: int, expected_ticks: int, cancel: Callable[[], None]):
        self.action_id = action_id
        self.chunk_id = chunk_id
        self.expected_ticks = expected_ticks
        self._cancel = cancel
        self._executed_ticks = 0
        self.deadline_monotonic_s: float | None = None
        self._result: dict[str, Any] | None = None
        self._condition = threading.Condition()

    @property
    def executed_ticks(self) -> int:
        with self._condition:
            return self._executed_ticks

    @property
    def done(self) -> bool:
        with self._condition:
            return self._result is not None

    def note_progress(self, count: int) -> None:
        with self._condition:
            if self._result is not None:
                return
            if not self._executed_ticks <= count <= self.expected_ticks:
                raise ValueError("invalid receipt progress count")
            self._executed_ticks = count

    def complete(self, result: dict[str, Any]) -> None:
        with self._condition:
            if self._result is None:
                self._result = {**copy.deepcopy(result), "executed_ticks": self._executed_ticks, "action_id": self.action_id}
                self._condition.notify_all()

    def interrupt(self, reason: str) -> None:
        status = {
            "hold": "HELD", "takeover": "TAKEN_OVER", "fault": "FAULTED",
            "handback_requires_fresh_chunk": "HELD", "source_reset": "HELD",
            "hardware_write_rejected": "FAULTED", "receipts_dropped": "FAULTED",
        }.get(reason, "CANCELLED")
        self.complete({"status": status, "reason": reason})

    def cancel(self) -> None:
        self._cancel()

    def result(self, timeout_s: float) -> dict[str, Any]:
        if not np.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        with self._condition:
            if self._result is None and not self._condition.wait_for(lambda: self._result is not None, timeout=timeout_s):
                raise FutureTimeout()
            assert self._result is not None
            return copy.deepcopy(self._result)


@dataclass(frozen=True)
class PendingIntent:
    chunk: AbsoluteJointChunk
    token: IntentToken
    execution: ChunkExecution
    chunk_id: int


@dataclass(frozen=True)
class _ActiveIntent:
    pending: PendingIntent
    targets: tuple[JointTarget, ...]
    actions: tuple[np.ndarray, ...]
    indices: deque[int]


class RPentIntentSource:
    """P1: nonblocking local targets; no write function or external callbacks."""

    name = Source.POLICY

    def __init__(self):
        self._lock = threading.Lock()
        self._reset = threading.Event()
        self._active: _ActiveIntent | None = None
        self._next_chunk_id = 0
        self._closed = False
        self._blocked_reason: str | None = None

    def submit(self, chunk: AbsoluteJointChunk, token: IntentToken) -> ChunkExecution:
        if abs(float(chunk.rate_hz) - 30.0) > 1e-9:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "NERO RPent chunks must execute at 30 Hz")
        if token.action_id != chunk.action_id:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "intent token and chunk action ids do not match")
        self.drain_reset()
        # All array construction/validation runs on the submitting RPC worker.
        targets = tuple(JointTarget(q, float(g)) for q, g in zip(chunk.positions_rad, chunk.gripper_opening_m))
        actions = tuple(np.r_[target.q, target.gripper / NERO_GRIPPER_MAX_M] for target in targets)
        with self._lock:
            if self._closed:
                raise RPentError(ErrorCode.INVALID_STATE, "RPent intent source is closed")
            if self._blocked_reason is not None:
                raise RPentError(ErrorCode.INVALID_STATE, f"execution source requires reset: {self._blocked_reason}")
            if self._reset.is_set():
                raise RPentError(ErrorCode.RESOURCE_BUSY, "source reset is pending", retryable=True)
            if self._active is not None:
                raise RPentError(ErrorCode.RESOURCE_BUSY, "an RPent intent is awaiting receipt confirmation", retryable=True)
            chunk_id = self._next_chunk_id
            self._next_chunk_id += 1
            execution = ChunkExecution(
                action_id=chunk.action_id, chunk_id=chunk_id, expected_ticks=len(targets),
                cancel=lambda: self.cancel_chunk(chunk_id, "cancelled"),
            )
            pending = PendingIntent(chunk, token, execution, chunk_id)
            self._active = _ActiveIntent(pending, targets, actions, deque(range(len(targets))))
            return execution

    def pending(self) -> PendingIntent | None:
        active = self._active
        return None if active is None else active.pending

    def cancel_chunk(self, chunk_id: int, reason: str) -> None:
        with self._lock:
            active = self._active
            if active is None or active.pending.chunk_id != chunk_id:
                return
            self._active = None
        active.pending.execution.interrupt(reason)

    def cancel_pending(self, reason: str) -> None:
        with self._lock:
            active, self._active = self._active, None
        if active is not None:
            active.pending.execution.interrupt(reason)

    def complete(self, chunk_id: int, result: dict[str, Any]) -> None:
        with self._lock:
            active = self._active
            if active is None or active.pending.chunk_id != chunk_id:
                return
            self._active = None
            if result.get("status") != "COMPLETED":
                self._blocked_reason = str(result.get("reason"))
        active.pending.execution.complete(result)

    def reset(self) -> None:
        """Arbiter may call this on its control thread: no lock or callbacks."""
        self._reset.set()

    def drain_reset(self) -> None:
        """Only RPC/receipt workers drain and notify the cancelled future."""
        if self._reset.is_set():
            with self._lock:
                self._reset.clear()
                active, self._active = self._active, None
                self._blocked_reason = None
            if active is not None:
                active.pending.execution.interrupt("source_reset")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            active, self._active = self._active, None
        if active is not None:
            active.pending.execution.interrupt("shutdown")

    def next_target(self, tick: int, snap: Any) -> TargetSample | object:
        del snap
        if self._closed or self._reset.is_set():
            return STARVED
        active = self._active
        if active is None:
            return STARVED
        # CPython publishes the immutable block through one reference; deque
        # popleft is atomic. RPC/monitor locks never delay the control reader.
        try:
            index = active.indices.popleft()
        except IndexError:
            return STARVED
        if self._closed or self._reset.is_set() or self._active is not active:
            return STARVED
        action = active.actions[index]
        return TargetSample(
            tick, active.targets[index], Source.POLICY,
            ExecutedStep(active.pending.chunk_id, index, tick, action), action,
        )


def bind_execution(submission: object, expected_ticks: int, deadline_monotonic_s: float) -> ChunkExecution:
    if not isinstance(submission, ChunkExecution):
        raise TypeError("RPent submission did not return a ChunkExecution")
    if submission.expected_ticks != expected_ticks:
        raise RPentError(ErrorCode.INTERNAL, "execution tick budget does not match the submitted chunk")
    if not np.isfinite(deadline_monotonic_s):
        raise ValueError("execution deadline must be finite")
    submission.deadline_monotonic_s = float(deadline_monotonic_s)
    return submission
