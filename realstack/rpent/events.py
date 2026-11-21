"""Immutable Loom event bridge kept outside the control hot path."""
from __future__ import annotations

from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
from enum import Enum
from queue import Empty, SimpleQueue
from typing import Any, Callable, Generic, Mapping, Protocol, TypeVar
import uuid

from .capabilities import CapabilitySnapshot
from .errors import ErrorCode, RPentError
from .toolkit import Toolkit

T = TypeVar("T")


class PendingHook(Protocol, Generic[T]):
    def result(self, timeout_s: float) -> T: ...
    def cancel(self) -> None: ...


class EventType(str, Enum):
    EPISODE_STARTED = "EpisodeStarted"
    OBSERVATION_CAPTURED = "ObservationCaptured"
    DECISION_PROPOSED = "DecisionProposed"
    CAPABILITY_CHECKED = "CapabilityChecked"
    ACTION_SUBMITTED = "ActionSubmitted"
    SAFETY_EVALUATED = "SafetyEvaluated"
    ACTION_COMPLETED = "ActionCompleted"
    HOLD_ENTERED = "HoldEntered"
    INTERVENTION_STARTED = "InterventionStarted"
    INTERVENTION_ENDED = "InterventionEnded"
    EPISODE_TERMINATED = "EpisodeTerminated"
    OPERATOR_LABEL_RECORDED = "OperatorLabelRecorded"
    ARTIFACT_RECORDED = "ArtifactRecorded"
    PROMOTION_EVALUATED = "PromotionEvaluated"


@dataclass(frozen=True)
class LoomEvent:
    event_type: EventType
    monotonic_timestamp_s: float
    episode_id: str | None
    payload: Mapping[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    schema_version: str = "nero.loom.event.v1"
    causation_id: str | None = None
    correlation_id: str | None = None
    artifact_refs: tuple[str, ...] = ()


class BufferedEventSink:
    """Control-facing writes are non-blocking; consumers drain elsewhere."""

    def __init__(self) -> None:
        self._queue: SimpleQueue[LoomEvent] = SimpleQueue()

    def emit(self, event: LoomEvent) -> None:
        self._queue.put(event)

    def drain(self, limit: int | None = None) -> list[LoomEvent]:
        events: list[LoomEvent] = []
        while limit is None or len(events) < limit:
            try:
                events.append(self._queue.get_nowait())
            except Empty:
                break
        return events


@dataclass(frozen=True)
class CandidateDecision:
    tool_name: str
    payload: Mapping[str, Any]
    required_capabilities: tuple[str, ...]
    revision: int = 0


class DecisionHookRunner:
    """Hook work runs in an injected worker; returned decisions regain no authority."""

    def __init__(
        self,
        schema_validator: Callable[[CandidateDecision], None],
        safety_validator: Callable[[CandidateDecision], None],
        toolkit: Toolkit,
    ) -> None:
        self.schema_validator = schema_validator
        self.safety_validator = safety_validator
        self.toolkit = toolkit

    def run(
        self,
        decision: CandidateDecision,
        submit_hook: Callable[[CandidateDecision], PendingHook[CandidateDecision | None]],
        capabilities: CapabilitySnapshot,
        *,
        timeout_s: float,
    ) -> CandidateDecision | None:
        pending = submit_hook(decision)
        try:
            candidate = pending.result(timeout_s)
        except (TimeoutError, FutureTimeout) as exc:
            pending.cancel()
            raise RPentError(ErrorCode.POLICY_TIMEOUT, "Loom decision hook timed out") from exc
        if candidate is None:
            return None
        candidate = replace(candidate, revision=decision.revision + 1)
        self.schema_validator(candidate)
        spec = self.toolkit.preflight(candidate.tool_name, capabilities)
        candidate = replace(candidate, required_capabilities=spec.required_capabilities)
        self.safety_validator(candidate)
        return candidate
