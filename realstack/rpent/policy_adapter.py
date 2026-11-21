"""Validated intent adapter; the composition root connects it to realstack."""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable

import numpy as np

from .contracts import AbsoluteJointChunk, NERO_GRIPPER_MAX_M, NERO_VLA_MODEL_HORIZON
from .errors import ErrorCode, RPentError


@dataclass(frozen=True)
class IntentToken:
    generation: int
    action_id: str


class PolicyIntentAdapter:
    """Owns no hardware and no control loop; it only submits validated intents."""

    def __init__(self, submit_chunk: Callable[[AbsoluteJointChunk, IntentToken], object], cancel_pending: Callable[[str], None]):
        self._submit_chunk = submit_chunk
        self._cancel_pending = cancel_pending
        self._generation = 0
        self._last_invalidation_reason: str | None = None
        self._lock = threading.RLock()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def last_invalidation_reason(self) -> str | None:
        with self._lock:
            return self._last_invalidation_reason

    def from_model_actions(self, actions: np.ndarray, *, action_id: str, source_observation_seq: int | None = None) -> AbsoluteJointChunk:
        model = np.asarray(actions, dtype=np.float64)
        if model.ndim != 2 or model.shape[1] != 8 or not 1 <= model.shape[0] <= NERO_VLA_MODEL_HORIZON:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, f"VLA output must have shape [1..10,8], got {model.shape}")
        if not np.all(np.isfinite(model)):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "VLA output contains non-finite values")
        grip = model[:, 7]
        if np.any(grip < 0.0) or np.any(grip > 1.0):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "VLA gripper output must be in [0,1]")
        return AbsoluteJointChunk(
            positions_rad=model[:, :7],
            gripper_opening_m=grip * NERO_GRIPPER_MAX_M,
            rate_hz=30.0,
            source_observation_seq=source_observation_seq,
            action_id=action_id,
        )

    def submit(
        self,
        chunk: AbsoluteJointChunk,
        *,
        expected_generation: int | None = None,
        before_submit: Callable[[], None] | None = None,
    ) -> tuple[IntentToken, object]:
        with self._lock:
            if expected_generation is not None and expected_generation != self._generation:
                raise RPentError(
                    ErrorCode.ACTION_REJECTED,
                    "policy authority changed before intent submission",
                )
            if before_submit is not None:
                before_submit()
                if expected_generation is not None:
                    self.assert_current(IntentToken(expected_generation, chunk.action_id))
            token = IntentToken(self._generation, chunk.action_id)
            return token, self._submit_chunk(chunk, token)

    def assert_current(self, token: IntentToken) -> None:
        with self._lock:
            if token.generation != self._generation:
                raise RPentError(ErrorCode.ACTION_REJECTED, "intent belongs to an invalidated policy generation")

    def invalidate(self, reason: str) -> None:
        with self._lock:
            self._generation += 1
            self._last_invalidation_reason = reason
            self._cancel_pending(reason)

    def on_hold(self) -> None:
        self.invalidate("hold")

    def on_takeover(self) -> None:
        self.invalidate("takeover")

    def on_fault(self) -> None:
        self.invalidate("fault")

    def on_handback(self) -> None:
        self.invalidate("handback_requires_fresh_chunk")
