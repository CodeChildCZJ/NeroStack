import threading
from types import SimpleNamespace

import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.core.events import InterventionEvent, ListSink
from realstack.core.types import ArmState, Source, Stamped
from realstack.perception.hub import SensorSnapshot
from realstack.policy.arbiter import Arbiter
from realstack.policy.loop import ControlLoop, LoopParts
from realstack.policy.sources import HoldSource, STARVED
from realstack.safety.chain import SafetyChain
from realstack.safety.state import SafetyState
from realstack.safety.watchdog import Watchdog
from realstack.rpent.contracts import AbsoluteJointChunk
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.apps.rpent_intent_source import RPentIntentSource
from realstack.rpent.policy_adapter import IntentToken, PolicyIntentAdapter


class ScriptedIntervention:
    def __init__(self, script):
        self.script, self.index = script, 0

    def poll(self):
        actions = self.script.get(self.index, ())
        self.index += 1
        return [InterventionEvent(0.0, "", action) for action in actions]


class Hub:
    def __init__(self, clock):
        self.clock = clock
        self.q = np.zeros(7)
        self.gripper = 0.04

    def snapshot(self, tick):
        state = ArmState(self.q, self.gripper, {})
        stamped = Stamped(state, self.clock.now(), self.clock.now(), tick)
        return SensorSnapshot(tick, self.clock.now(), stamped, {}, {})


class Motion:
    def __init__(self, hub):
        self.targets, self.hub, self.receipts = [], hub, None

    def bind_receipts(self, receipts):
        self.receipts = receipts

    def start(self):
        pass

    def stop(self):
        pass

    def set_target(self, target, ref=None):
        self.targets.append(target)
        self.hub.q = target.q
        self.hub.gripper = target.gripper
        if self.receipts is not None:
            self.receipts.written(ref, "arm")
            if target.gripper is not None:
                self.receipts.written(ref, "gripper")
        return True


def _loop(*, intervention=None, motion_class=Motion):
    clock = FakeClock()
    sink = ListSink()
    state = SafetyState(sink, clock)
    source = RPentIntentSource()
    arbiter = Arbiter({Source.POLICY: source, Source.HOLD: HoldSource()}, Source.POLICY, state, sink=sink)
    hub = Hub(clock)
    motion = motion_class(hub)
    parts = LoopParts(
        hub=hub, arbiter=arbiter, shapers=[], safety=SafetyChain([]), safety_state=state,
        watchdog=Watchdog(1.0, clock, state), motion=motion,
        intervention=intervention or ScriptedIntervention({}), sink=sink,
    )
    profile = SimpleNamespace(control=SimpleNamespace(hz=30.0, max_steps=None), policy=SimpleNamespace(action_hz=None))
    return ControlLoop(profile, parts, clock), motion, source


def _chunk(count=4, action_id="action"):
    positions = np.zeros((count, 7), dtype=np.float64)
    positions[:, 0] = np.linspace(0.01, 0.04, count)
    return AbsoluteJointChunk(positions, np.linspace(0.02, 0.03, count), rate_hz=30.0, action_id=action_id)


def test_source_rejects_rate_token_mismatch_and_parallel_intent():
    source = RPentIntentSource()
    chunk = _chunk()
    with pytest.raises(RPentError) as mismatch:
        source.submit(chunk, IntentToken(0, "other"))
    assert mismatch.value.code is ErrorCode.INVALID_ARGUMENT
    receipt = source.submit(chunk, IntentToken(0, chunk.action_id))
    with pytest.raises(RPentError) as busy:
        source.submit(_chunk(action_id="second"), IntentToken(0, "second"))
    assert busy.value.code is ErrorCode.RESOURCE_BUSY
    receipt.cancel()
    wrong_rate = AbsoluteJointChunk(np.zeros((1, 7)), np.zeros(1), rate_hz=20.0, action_id="slow")
    with pytest.raises(RPentError, match="30 Hz"):
        source.submit(wrong_rate, IntentToken(0, "slow"))


def test_sampling_all_targets_does_not_confirm_any_execution():
    source = RPentIntentSource()
    chunk = _chunk()
    receipt = source.submit(chunk, IntentToken(0, chunk.action_id))
    samples = [source.next_target(i, None) for i in range(4)]
    assert [s.step.index for s in samples] == list(range(4))
    assert all(np.array_equal(s.target.q, chunk.positions_rad[i]) for i, s in enumerate(samples))
    assert source.next_target(4, None) is STARVED
    assert not receipt.done and receipt.executed_ticks == 0
    assert not hasattr(source, "execute_target") and not hasattr(source, "on_executed")
    assert not hasattr(source, "on_control_state")


def test_source_contention_and_reset_do_not_wait_on_rpc_lock():
    source = RPentIntentSource()
    chunk = _chunk()
    receipt = source.submit(chunk, IntentToken(0, chunk.action_id))
    with source._lock:
        assert source.next_target(0, None).step.index == 0
        source.reset()
    assert source.next_target(1, None) is STARVED
    source.drain_reset()
    assert receipt.result(0)["status"] == "HELD"
    assert source.pending() is None


def test_policy_adapter_generation_cancels_source_future():
    source = RPentIntentSource()
    adapter = PolicyIntentAdapter(source.submit, source.cancel_pending)
    chunk = _chunk()
    token, receipt = adapter.submit(chunk)
    assert token.generation == 0
    adapter.on_takeover()
    assert receipt.result(0)["status"] == "TAKEN_OVER"
    assert receipt.result(0)["executed_ticks"] == 0
    assert source.next_target(0, None) is STARVED


def test_late_cancel_does_not_cancel_a_new_chunk():
    source = RPentIntentSource()
    first = source.submit(_chunk(), IntentToken(0, "action"))
    first.cancel()
    second = source.submit(_chunk(action_id="second"), IntentToken(0, "second"))
    first.cancel()
    assert source.pending().execution is second and not second.done


def test_failed_execution_requires_an_explicit_source_reset():
    source = RPentIntentSource()
    receipt = source.submit(_chunk(), IntentToken(0, "action"))
    source.complete(receipt.chunk_id, {"status": "FAULTED", "reason": "receipts_dropped"})
    with pytest.raises(RPentError, match="requires reset"):
        source.submit(_chunk(), IntentToken(0, "action"))
    source.reset()
    source.drain_reset()
    assert not source.submit(_chunk(), IntentToken(1, "action")).done


def test_submit_close_race_never_leaves_a_waiting_receipt():
    for index in range(20):
        source = RPentIntentSource()
        barrier = threading.Barrier(3)
        receipts, errors = [], []
        chunk = _chunk(action_id=f"race-{index}")

        def submit():
            barrier.wait()
            try:
                receipts.append(source.submit(chunk, IntentToken(0, chunk.action_id)))
            except RPentError as error:
                errors.append(error)

        def close():
            barrier.wait()
            source.close()

        submitter = threading.Thread(target=submit)
        closer = threading.Thread(target=close)
        submitter.start()
        closer.start()
        barrier.wait()
        submitter.join(timeout=1)
        closer.join(timeout=1)
        assert not submitter.is_alive() and not closer.is_alive()
        assert len(receipts) + len(errors) == 1
        if receipts:
            assert receipts[0].result(0)["status"] == "CANCELLED"
        else:
            assert errors[0].code is ErrorCode.INVALID_STATE
