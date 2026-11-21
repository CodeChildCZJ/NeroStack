"""Thread-safe single-writer lease, fencing and idempotency validation."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import threading
from typing import Any, Callable, Iterator, Mapping

from realstack.core.clock import Clock

from .contracts import MutationContext
from .errors import ErrorCode, RPentError
from .serialization import to_jsonable


@dataclass(frozen=True)
class SessionLease:
    session_id: str
    owner_id: str
    fencing_token: int
    acquired_at_monotonic_s: float
    expires_at_monotonic_s: float


@dataclass(frozen=True)
class CachedResult:
    payload_digest: str
    result: Any


def canonical_digest(payload: Mapping[str, Any] | object) -> str:
    try:
        raw = json.dumps(to_jsonable(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RPentError(ErrorCode.INVALID_ARGUMENT, f"request payload is not canonicalizable: {exc}") from exc
    return hashlib.sha256(raw).hexdigest()


class LeaseManager:
    """All methods are safe under concurrent RPC dispatch and control-loop ticks."""

    def __init__(
        self,
        clock: Clock,
        *,
        default_ttl_s: float = 5.0,
        on_revoke: Callable[[str, str], None] | None = None,
    ) -> None:
        if default_ttl_s <= 0:
            raise ValueError("default_ttl_s must be positive")
        self.clock = clock
        self.default_ttl_s = float(default_ttl_s)
        self.on_revoke = on_revoke
        self._lease: SessionLease | None = None
        self._next_fencing_token = 1
        self._cache: dict[tuple[str, int, str], CachedResult] = {}
        self._inflight: dict[tuple[str, int, str], str] = {}
        self._condition = threading.Condition(threading.RLock())

    @property
    def active(self) -> SessionLease | None:
        revoked = None
        with self._condition:
            revoked = self._expire_locked()
            lease = self._lease
        self._notify_revoke(revoked, "expired")
        return lease

    def acquire(self, owner_id: str, session_id: str, *, ttl_s: float | None = None) -> SessionLease:
        revoked = None
        with self._condition:
            revoked = self._expire_locked()
            if self._lease is not None:
                raise RPentError(
                    ErrorCode.SESSION_BUSY,
                    "the robot already has a write owner",
                    retryable=True,
                    details={"owner_id": self._lease.owner_id},
                )
            if not owner_id or not session_id:
                raise RPentError(ErrorCode.INVALID_ARGUMENT, "owner_id and session_id are required")
            now = self.clock.now()
            lease = SessionLease(
                session_id,
                owner_id,
                self._next_fencing_token,
                now,
                now + self._ttl(ttl_s),
            )
            self._next_fencing_token += 1
            self._lease = lease
        self._notify_revoke(revoked, "expired")
        return lease

    def heartbeat(self, session_id: str, fencing_token: int, *, ttl_s: float | None = None) -> SessionLease:
        with self._condition:
            revoked = self._expire_locked()
            if revoked is None:
                lease = self._require_lease_locked(session_id, fencing_token)
                renewed = SessionLease(
                    lease.session_id,
                    lease.owner_id,
                    lease.fencing_token,
                    lease.acquired_at_monotonic_s,
                    self.clock.now() + self._ttl(ttl_s),
                )
                self._lease = renewed
            else:
                renewed = None
        self._notify_revoke(revoked, "expired")
        if renewed is None:
            raise RPentError(ErrorCode.LEASE_EXPIRED, "write lease expired", retryable=True)
        return renewed

    def release(self, session_id: str, fencing_token: int) -> None:
        with self._condition:
            revoked = self._expire_locked()
            if revoked is None:
                revoked = self._require_lease_locked(session_id, fencing_token)
                self._lease = None
                self._condition.notify_all()
                reason = "released"
            else:
                reason = "expired"
        self._notify_revoke(revoked, reason)

    def tick(self) -> bool:
        """Must run from the realstack control/watchdog tick, even with no RPC traffic."""
        with self._condition:
            revoked = self._expire_locked()
        self._notify_revoke(revoked, "expired")
        return revoked is not None

    def validate(self, mutation: MutationContext, *, env_revision: int) -> None:
        with self._condition:
            revoked = self._expire_locked()
            if revoked is None:
                self._validate_locked(mutation, env_revision=env_revision)
        self._notify_revoke(revoked, "expired")
        if revoked is not None:
            raise RPentError(ErrorCode.LEASE_EXPIRED, "write lease expired", retryable=True)

    def validate_continuing(self, mutation: MutationContext) -> None:
        """Recheck ownership/deadline during a long operation after its initial revision check."""
        with self._condition:
            revoked = self._expire_locked()
            if revoked is None:
                self._require_lease_locked(mutation.session_id, mutation.fencing_token)
                if self.clock.now() >= mutation.deadline_monotonic_s:
                    raise RPentError(ErrorCode.LEASE_EXPIRED, "request deadline has passed")
        self._notify_revoke(revoked, "expired")
        if revoked is not None:
            raise RPentError(ErrorCode.LEASE_EXPIRED, "write lease expired", retryable=True)

    @contextmanager
    def submission_scope(self, mutation: MutationContext) -> Iterator[SessionLease]:
        """Keep ownership stable only while a short intent is checked and queued.

        Never hold this scope during planning, hardware I/O or receipt waits.
        Revocation callbacks still run after the lease lock has been released.
        """
        revoked = None
        try:
            with self._condition:
                revoked = self._expire_locked()
                if revoked is not None:
                    raise RPentError(ErrorCode.LEASE_EXPIRED, "write lease expired", retryable=True)
                lease = self._require_lease_locked(mutation.session_id, mutation.fencing_token)
                if self.clock.now() >= mutation.deadline_monotonic_s:
                    raise RPentError(ErrorCode.LEASE_EXPIRED, "request deadline has passed")
                try:
                    yield lease
                finally:
                    revoked = self._expire_locked()
        finally:
            self._notify_revoke(revoked, "expired")

    def execute_mutation(
        self,
        mutation: MutationContext,
        payload: Mapping[str, Any],
        *,
        env_revision: int,
        operation: Callable[[], Any],
    ) -> Any:
        """Execute once under concurrent retries without blocking the lease watchdog."""
        digest = canonical_digest(payload)
        key = (mutation.session_id, mutation.fencing_token, mutation.idempotency_key)
        while True:
            with self._condition:
                revoked = self._expire_locked()
                if revoked is not None:
                    break
                self._require_lease_locked(mutation.session_id, mutation.fencing_token)
                previous = self._cache.get(key)
                if previous is not None:
                    if previous.payload_digest != digest:
                        raise self._idempotency_conflict(mutation.idempotency_key)
                    return previous.result
                running = self._inflight.get(key)
                if running is not None:
                    if running != digest:
                        raise self._idempotency_conflict(mutation.idempotency_key)
                    self._condition.wait()
                    continue
                self._validate_locked(mutation, env_revision=env_revision)
                self._inflight[key] = digest
                break
        if revoked is not None:
            self._notify_revoke(revoked, "expired")
            raise RPentError(ErrorCode.LEASE_EXPIRED, "write lease expired", retryable=True)
        try:
            result = operation()
        except BaseException:
            with self._condition:
                self._inflight.pop(key, None)
                self._condition.notify_all()
            raise
        with self._condition:
            self._cache[key] = CachedResult(digest, result)
            self._inflight.pop(key, None)
            self._condition.notify_all()
        return result

    def _validate_locked(self, mutation: MutationContext, *, env_revision: int) -> None:
        self._require_lease_locked(mutation.session_id, mutation.fencing_token)
        now = self.clock.now()
        if now >= mutation.deadline_monotonic_s:
            raise RPentError(ErrorCode.LEASE_EXPIRED, "request deadline has passed", details={"now": now})
        if mutation.expected_env_revision != env_revision:
            raise RPentError(
                ErrorCode.STALE_REVISION,
                "request was based on a stale environment state",
                details={"expected": mutation.expected_env_revision, "actual": env_revision},
            )

    def _expire_locked(self) -> SessionLease | None:
        if self._lease is None or self.clock.now() < self._lease.expires_at_monotonic_s:
            return None
        revoked = self._lease
        self._lease = None
        self._condition.notify_all()
        return revoked

    def _require_lease_locked(self, session_id: str, fencing_token: int) -> SessionLease:
        if self._lease is None:
            raise RPentError(ErrorCode.LEASE_EXPIRED, "no active write lease", retryable=True)
        if session_id != self._lease.session_id or fencing_token != self._lease.fencing_token:
            raise RPentError(
                ErrorCode.STALE_FENCING_TOKEN,
                "session does not own the current fencing token",
                details={"active_fencing_token": self._lease.fencing_token},
            )
        return self._lease

    def _notify_revoke(self, lease: SessionLease | None, reason: str) -> None:
        if lease is not None and self.on_revoke is not None:
            self.on_revoke(lease.session_id, reason)

    def _ttl(self, ttl_s: float | None) -> float:
        ttl = self.default_ttl_s if ttl_s is None else float(ttl_s)
        if ttl <= 0:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "lease TTL must be positive")
        return ttl

    @staticmethod
    def _idempotency_conflict(key: str) -> RPentError:
        return RPentError(
            ErrorCode.DUPLICATE_REQUEST_CONFLICT,
            "idempotency key was reused with a different payload",
            details={"idempotency_key": key},
        )
