"""Cancel-aware RPent operations over an exclusively owned PolicyClient.

Cancellation invalidates the local reply; it does not stop remote inference.
The existing single-worker dispatcher retains the connection until that reply
has been drained. A stuck connection requires explicit replacement by its owner.
"""
from __future__ import annotations

import copy
import math
import threading
import time
from typing import Any, Mapping, TYPE_CHECKING

from realstack.core.clock import Clock
from realstack.core.errors import PolicyError
from realstack.core.types import InferRequest
from realstack.policy.dispatch import InferTimeout, ThreadDispatcher, WorkerStuck

from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.openpi_provider import _validate_server_metadata

if TYPE_CHECKING:
    from realstack.policy.transport import PolicyClient


class _PendingInference:
    def __init__(self, owner: NeroOpenPIWorker, request: InferRequest, deadline: float):
        self._owner = owner
        self._request = request
        self._deadline = deadline
        self._cancelled = False
        self._ready = False
        self._value: Any = None
        self._error: Exception | None = None

    def result(self, timeout_s: float) -> Any:
        timeout_s = float(timeout_s)
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        deadline = time.monotonic() + timeout_s
        first_poll = True
        while True:
            with self._owner._lock:
                if self._cancelled or self._owner._closed:
                    raise RPentError(ErrorCode.INVALID_STATE, "inference operation cancelled")
                if not first_poll and time.monotonic() >= deadline:
                    self._cancelled = True
                    raise TimeoutError("RPent inference wait timed out; reply invalidated")
                self._owner._drain_locked()
                if self._ready:
                    if self._error is not None:
                        raise self._error
                    return self._value
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._cancelled = True
                    raise TimeoutError("RPent inference wait timed out; reply invalidated")
                first_poll = False
            # The dispatcher waits on worker completion; bounded slices also
            # let a concurrent lease cancellation or close wake this caller.
            self._owner._dispatcher.wait(min(remaining, 0.01))

    def cancel(self) -> None:
        with self._owner._lock:
            self._cancelled = True
            self._value = None


class NeroOpenPIWorker:
    """Adapt realstack PolicyClient.infer/metadata without connecting services.

The caller must give this worker exclusive use of its connected client. It
also owns closing that client; this class only closes its dispatcher thread.
Pass submit and server_metadata to build_nero_rpent_binding. Construction reads
and validates actual metadata before starting a worker; read failures propagate.
"""

    def __init__(
        self,
        client: PolicyClient,
        clock: Clock,
        *,
        timeout_s: float = 30.0,
        join_timeout_s: float = 0.1,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        if not math.isfinite(join_timeout_s) or join_timeout_s < 0:
            raise ValueError("join_timeout_s must be finite and nonnegative")
        metadata = client.metadata()
        _validate_server_metadata(metadata)
        self._metadata = copy.deepcopy(metadata)
        self._lock = threading.Lock()
        self._closed = False
        self._failed = False
        self._sequence = 0
        self._active: _PendingInference | None = None
        self._clock = clock
        self._timeout_s = timeout_s
        self._dispatcher = ThreadDispatcher(
            client, clock, timeout_s=timeout_s, join_timeout_s=join_timeout_s
        )

    @property
    def server_metadata(self) -> Mapping[str, Any] | None:
        return copy.deepcopy(self._metadata)

    def submit(self, payload: Mapping[str, Any]) -> _PendingInference:
        with self._lock:
            if self._closed:
                raise RPentError(ErrorCode.INVALID_STATE, "RPent inference worker closed")
            self._drain_locked()
            if self._failed or self._dispatcher.dead:
                raise RPentError(
                    ErrorCode.POLICY_UNAVAILABLE,
                    "inference connection unusable; replace the owned connection before retrying",
                )
            if self._dispatcher.busy:
                raise RPentError(
                    ErrorCode.RESOURCE_BUSY,
                    "previous inference still occupies the connection",
                    retryable=True,
                )
            self._sequence += 1
            request = InferRequest(tick=self._sequence, obs=copy.deepcopy(dict(payload)))
            pending = _PendingInference(self, request, self._clock.now() + self._timeout_s)
            self._dispatcher.submit(request)
            self._active = pending
            return pending

    def _drain_locked(self) -> None:
        active = self._active
        try:
            completed = self._dispatcher.poll()
        except InferTimeout:
            if active is not None and not active._ready and not active._cancelled:
                active._error = TimeoutError("RPent inference dispatcher timed out")
                active._ready = True
        except (WorkerStuck, PolicyError) as exc:
            # An error may occur after send but before recv. Reusing that
            # connection could associate the previous response with new input.
            self._failed = True
            if active is not None and not active._ready and not active._cancelled:
                active._error = RPentError(ErrorCode.POLICY_UNAVAILABLE, str(exc))
                active._ready = True
        else:
            if completed is not None and active is not None:
                request, value = completed
                if request is active._request and not active._cancelled and not active._ready:
                    if self._clock.now() >= active._deadline:
                        active._error = TimeoutError("RPent inference reply arrived after dispatcher deadline")
                    else:
                        active._value = value
                    active._ready = True
        if not self._dispatcher.busy:
            self._active = None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._active is not None:
                self._active._cancelled = True
                self._active._value = None
        self._dispatcher.close()

    def __enter__(self) -> NeroOpenPIWorker:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
