"""D30 regression evidence for the isolated control-path review."""
import numpy as np
import pytest

from realstack.core.types import Source
from realstack.apps.rpent_execution import RPentExecutionMonitor
from realstack.rpent.policy_adapter import IntentToken

from .test_intent_source import _chunk, _loop


def _trace_tick(loop, monkeypatch, *, accepted):
    events = []
    write = loop.parts.motion.set_target
    note_sent = loop.parts.arbiter.note_sent
    feed = loop.parts.watchdog.feed
    check = loop.parts.watchdog.check

    def set_target(target, ref=None):
        events.append("write")
        return write(target, ref=ref) if accepted else False

    def note(target):
        events.append("note_sent")
        note_sent(target)

    def watchdog_feed():
        events.append("feed")
        feed()

    def watchdog_check():
        events.append("check")
        return check()

    class Shaper:
        def apply(self, sample, snap):
            return sample

        def on_sent(self, target):
            events.append("on_sent")

    monkeypatch.setattr(loop.parts.motion, "set_target", set_target)
    monkeypatch.setattr(loop.parts.arbiter, "note_sent", note)
    monkeypatch.setattr(loop.parts.watchdog, "feed", watchdog_feed)
    monkeypatch.setattr(loop.parts.watchdog, "check", watchdog_check)
    loop.parts.shapers = [Shaper()]
    return events


def test_confirmed_write_preserves_note_sent_shaper_watchdog_order(monkeypatch):
    loop, motion, source = _loop()
    chunk = _chunk(count=1)
    receipt = source.submit(chunk, IntentToken(0, chunk.action_id))
    events = _trace_tick(loop, monkeypatch, accepted=True)
    monitor = RPentExecutionMonitor(loop, source, loop.clock, lambda reason: None)

    loop._tick(0, loop.dt, loop.clock.now())
    monitor.poll()

    assert events == ["write", "note_sent", "on_sent", "feed", "check"]
    # Replacing set_target intentionally disables backend ref attribution.
    assert receipt.executed_ticks == 0 and not receipt.done
    assert len(motion.targets) == 1
    assert loop.latest_snapshot().tick == 0


def test_failed_write_does_not_notify_shaper_or_feed_watchdog(monkeypatch):
    loop, motion, source = _loop()
    chunk = _chunk(count=1)
    receipt = source.submit(chunk, IntentToken(0, chunk.action_id))
    events = _trace_tick(loop, monkeypatch, accepted=False)

    loop._tick(0, loop.dt, loop.clock.now())

    assert events == ["write", "check"]
    assert not receipt.done
    assert receipt.executed_ticks == 0
    assert motion.targets == []


@pytest.mark.parametrize("mode", ["hold", "fault"])
def test_hold_and_fault_never_send_pending_policy_target(mode):
    loop, motion, source = _loop()
    chunk = _chunk(count=1)
    receipt = source.submit(chunk, IntentToken(0, chunk.action_id))
    getattr(loop.parts.safety_state, mode)("review")
    monitor = RPentExecutionMonitor(loop, source, loop.clock, lambda reason: None)

    loop._tick(0, loop.dt, loop.clock.now())
    monitor.poll()

    assert receipt.result(0)["executed_ticks"] == 0
    assert receipt.result(0)["status"] == {"hold": "HELD", "fault": "FAULTED"}[mode]
    assert loop.latest_snapshot().tick == 0
    if mode == "fault":
        assert motion.targets == []
    else:
        # HOLD still writes its frozen target; it never advances the pending chunk.
        assert len(motion.targets) == 1
        assert np.array_equal(motion.targets[0].q, np.zeros(7))
        assert not np.array_equal(motion.targets[0].q, chunk.positions_rad[0])
    assert loop.parts.arbiter.active is Source.POLICY
