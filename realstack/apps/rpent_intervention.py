"""Transfer RPent hold requests to the existing control-loop intervention port."""
from __future__ import annotations

import threading

from realstack.core.clock import Clock
from realstack.core.events import InterventionEvent, InterventionSource


class RPentInterventionSource:
    """RPC threads signal an Event; only the control loop changes safety state."""

    def __init__(self, previous: InterventionSource, clock: Clock):
        self._previous = previous
        self._clock = clock
        self._hold = threading.Event()
        self._reason = ""

    def request_hold(self, reason: str) -> None:
        self._reason = str(reason)
        self._hold.set()

    def poll(self) -> list[InterventionEvent]:
        # Clear before reading the previous source so a concurrent request is
        # retained for the next tick, or safely coalesces with this hold.
        pending = self._hold.is_set()
        reason = self._reason
        if pending:
            self._hold.clear()
        events = self._previous.poll()
        if pending:
            events.append(InterventionEvent(self._clock.now(), "rpent", "hold", {"reason": reason}))
        return events
