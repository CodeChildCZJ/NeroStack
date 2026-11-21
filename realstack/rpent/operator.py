"""Server-issued, one-time operator receipts."""
from __future__ import annotations

from dataclasses import dataclass
import secrets
import threading

from realstack.core.clock import Clock

from .contracts import ResetMode
from .errors import ErrorCode, RPentError


@dataclass(frozen=True)
class OperatorReceipt:
    receipt_id: str
    operator_id: str
    session_id: str
    mode: ResetMode
    scene_reset_id: str | None
    issued_at_monotonic_s: float
    expires_at_monotonic_s: float


class OperatorGate:
    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self._receipts: dict[str, OperatorReceipt] = {}
        self._lock = threading.Lock()

    def issue(
        self,
        *,
        operator_id: str,
        session_id: str,
        mode: ResetMode,
        ttl_s: float,
        scene_reset_id: str | None = None,
    ) -> OperatorReceipt:
        if not operator_id or not session_id or ttl_s <= 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "invalid operator receipt request")
        if mode is ResetMode.SCENE and not scene_reset_id:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "SCENE receipt requires scene_reset_id")
        now = self.clock.now()
        receipt = OperatorReceipt(
            secrets.token_urlsafe(24), operator_id, session_id, mode, scene_reset_id, now, now + ttl_s
        )
        with self._lock:
            self._receipts[receipt.receipt_id] = receipt
        return receipt

    def consume(self, receipt_id: str | None, *, session_id: str, mode: ResetMode) -> OperatorReceipt:
        if not receipt_id:
            raise RPentError(ErrorCode.NEEDS_OPERATOR, f"{mode.value} requires an operator receipt")
        with self._lock:
            receipt = self._receipts.pop(receipt_id, None)
        if receipt is None:
            raise RPentError(ErrorCode.NEEDS_OPERATOR, "operator receipt is unknown or already consumed")
        if self.clock.now() >= receipt.expires_at_monotonic_s:
            raise RPentError(ErrorCode.NEEDS_OPERATOR, "operator receipt expired")
        if receipt.session_id != session_id or receipt.mode is not mode:
            raise RPentError(ErrorCode.NEEDS_OPERATOR, "operator receipt does not match this session and operation")
        return receipt
