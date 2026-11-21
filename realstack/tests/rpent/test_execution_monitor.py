"""Actual loop/receipt-consumer tests with hardware-free motion and snapshots."""
from dataclasses import replace
import threading
import time

import pytest
import numpy as np

from realstack.apps.rpent_execution import RPentExecutionMonitor
from realstack.control.receipts import ReachParams, ReceiptLog
from realstack.core.errors import SafetyFault
from realstack.core.types import JointTarget, RxEvidence
from realstack.rpent.policy_adapter import IntentToken
from realstack.rpent.contracts import AbsoluteJointChunk

from .test_intent_source import _chunk, _loop, Motion, ScriptedIntervention


def setup_monitor(*, motion_class=Motion, **options):
    loop, motion, source = _loop(motion_class=motion_class)
    holds = []
    monitor = RPentExecutionMonitor(loop, source, loop.clock, holds.append, **options)
    return loop, motion, source, monitor, holds


def tick(loop, monitor, number):
    loop._tick(number, loop.dt, loop.clock.now())
    monitor.poll()
    loop.clock.advance(loop.dt)


def test_complete_requires_new_measured_samples_after_final_write():
    loop, _, source, monitor, holds = setup_monitor()
    chunk = _chunk()
    future = source.submit(chunk, IntentToken(0, chunk.action_id))
    for n in range(4):
        tick(loop, monitor, n)
    assert not future.done and future.executed_ticks == 4
    tick(loop, monitor, 4)
    assert not future.done
    tick(loop, monitor, 5)
    result = future.result(0)
    assert result["status"] == "COMPLETED"
    assert result["execution"]["reach"] == "reached"
    assert result["execution"]["account"]["n_written"] == 4
    assert result["execution"]["account"]["n_submitted"] == 4
    assert holds == []


@pytest.mark.parametrize("mode", ["hold", "fault"])
def test_safety_stop_preserves_only_resolved_policy_progress(mode):
    loop, _, source, monitor, _ = setup_monitor()
    future = source.submit(_chunk(6), IntentToken(0, "action"))
    tick(loop, monitor, 0)
    tick(loop, monitor, 1)
    getattr(loop.parts.safety_state, mode)("test")
    tick(loop, monitor, 2)
    result = future.result(0)
    assert result["status"] == {"hold": "HELD", "fault": "FAULTED"}[mode]
    assert result["executed_ticks"] == 2


def test_safety_rejection_is_not_counted_as_execution():
    loop, motion, source, monitor, _ = setup_monitor()
    future = source.submit(_chunk(), IntentToken(0, "action"))
    tick(loop, monitor, 0)

    def reject(*args, **kwargs):
        raise SafetyFault("test safety rejection")

    loop.parts.safety.apply = reject
    tick(loop, monitor, 1)
    assert future.result(0)["status"] == "FAULTED"
    assert future.executed_ticks == len(motion.targets) == 1


def test_acceptance_without_written_evidence_cannot_complete(monkeypatch):
    loop, motion, source, monitor, holds = setup_monitor(execution_timeout_s=0.1)
    monkeypatch.setattr(motion, "set_target", lambda target, ref=None: True)
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    for n in range(5):
        tick(loop, monitor, n)
    result = future.result(0)
    assert result["status"] == "HELD" and result["reason"] == "execution_timeout"
    assert result["executed_ticks"] == 0
    assert result["execution"]["account"]["n_written"] == 0
    assert holds == ["execution_timeout"]


def test_repeated_snapshot_polling_does_not_count_as_consecutive_reach():
    loop, _, source, monitor, _ = setup_monitor()
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    tick(loop, monitor, 0)
    tick(loop, monitor, 1)
    for _ in range(20):
        monitor.poll()
    assert not future.done
    tick(loop, monitor, 2)
    assert future.result(0)["status"] == "COMPLETED"


def test_stale_and_pre_write_measured_states_do_not_certify_reach():
    loop, _, source, monitor, _ = setup_monitor(max_sensor_age_s=0.05)
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    tick(loop, monitor, 0)
    before = loop.latest_snapshot()
    for sequence in (20, 21, 22):
        loop.last_snapshot = replace(before, arm=replace(before.arm, seq=sequence))
        loop.clock.advance(0.1)
        monitor.poll()
    assert not future.done
    loop.clock.advance(1)
    monitor.poll()
    assert future.result(0)["reason"] == "reach_timeout"


def test_new_sequence_with_duplicate_capture_time_is_not_a_new_reach_sample():
    loop, _, source, monitor, _ = setup_monitor()
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    tick(loop, monitor, 0)
    tick(loop, monitor, 1)
    original = loop.latest_snapshot()
    for seq in (10, 11, 12):
        loop.last_snapshot = replace(original, arm=replace(original.arm, seq=seq))
        monitor.poll()
    assert not future.done


def test_missing_event_window_faults_and_closes_next_chunk_gate():
    loop, _, source, monitor, holds = setup_monitor()
    loop.receipts = ReceiptLog(loop.clock, maxlen=16)
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    for i in range(20):
        loop.receipts.skipped(tick=i, source="hold", chunk_id=-1, chunk_index=-1, mode="running", reason="test")
    monitor.poll()
    assert future.result(0)["reason"] == "receipts_dropped"
    assert future.executed_ticks == 0 and holds == ["receipts_dropped"]


def test_final_streaming_target_may_be_written_by_identical_frozen_target():
    class StreamingMotion(Motion):
        previous = None

        def set_target(self, target, ref=None):
            self.hub.q, self.hub.gripper = target.q, target.gripper
            if self.previous is not None:
                self.receipts.superseded(self.previous, "arm", residual_rad=0.001, clamped=False)
                self.receipts.written(ref, "arm")
            self.receipts.written(ref, "gripper")
            self.previous = ref
            return True

    loop, _, source, monitor, _ = setup_monitor(motion_class=StreamingMotion)
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    for n in range(4):
        tick(loop, monitor, n)
    result = future.result(0)
    assert result["status"] == "COMPLETED" and result["executed_ticks"] == 1
    assert result["execution"]["account"]["n_written"] == 0
    assert result["execution"]["account"]["n_superseded"] == 1
    assert result["execution"]["reach"] == "reached"


def test_stationary_gripper_contact_is_not_reported_as_grasp_success():
    class BlockedGripper(Motion):
        def __init__(self, hub):
            super().__init__(hub)
            self.width = hub.gripper = 0.076

        def set_target(self, target, ref=None):
            accepted = super().set_target(target, ref=ref)
            self.width = max(0.047, self.width - 0.005)
            self.hub.gripper = self.width
            return accepted

    loop, _, source, monitor, _ = setup_monitor(motion_class=BlockedGripper)
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    for n in range(12):
        tick(loop, monitor, n)
    result = future.result(0)
    assert result["status"] == "COMPLETED"
    assert result["execution"]["reach"] == "blocked_contact"
    assert result["execution"]["grip_status"] == "blocked_closing"
    assert "grasp_success" not in result


def test_lifting_while_keeping_a_written_grip_does_not_require_moving_again():
    class BlockedGripper(Motion):
        def __init__(self, hub):
            super().__init__(hub)
            self.width = hub.gripper = 0.076

        def set_target(self, target, ref=None):
            accepted = super().set_target(target, ref=ref)
            self.width = max(0.047, self.width - 0.005)
            self.hub.gripper = self.width
            return accepted

    loop, _, source, monitor, _ = setup_monitor(motion_class=BlockedGripper)
    first = source.submit(_chunk(1), IntentToken(0, "action"))
    for n in range(12):
        tick(loop, monitor, n)
    assert first.result(0)["execution"]["reach"] == "blocked_contact"
    lifting = _chunk(1, action_id="lifting")
    second = source.submit(lifting, IntentToken(0, "lifting"))
    for n in range(12, 22):
        tick(loop, monitor, n)
    result = second.result(0)
    assert result["status"] == "COMPLETED"
    assert result["execution"]["account"]["grip_prior"] == "same"
    assert result["execution"]["account"]["grip_before_change"] is None


def test_only_written_grip_commands_are_carried_from_idle_receipts():
    loop, _, source, monitor, _ = setup_monitor()
    old = loop.receipts.submit(tick=-2, source="hold", chunk_id=-1, chunk_index=-1, mode="running",
                               target=JointTarget(np.zeros(7), 0.076))
    loop.receipts.written(old, "gripper")
    monitor.poll()
    # A different submitted command has no write evidence and cannot replace 0.076.
    loop.receipts.submit(tick=-1, source="hold", chunk_id=-1, chunk_index=-1, mode="running",
                         target=JointTarget(np.zeros(7), 0.02))
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    for n in range(4):
        tick(loop, monitor, n)
    result = future.result(0)
    assert result["execution"]["account"]["grip_prior"] == "changed"


@pytest.mark.parametrize("evidence", ["duplicate", "unproven", "missing"])
def test_gated_gripper_cannot_certify_reach_without_new_receive_evidence(evidence):
    loop, _, source, monitor, _ = setup_monitor()
    snapshot = loop.parts.hub.snapshot
    loop.parts.hub.rx_gating = True

    def proven_arm(tick_number):
        snap = snapshot(tick_number)
        rx = {} if evidence == "missing" else {"rx": RxEvidence(
            "gripper", "unproven" if evidence == "unproven" else "proven", 0.01,
            reason="not_proven" if evidence == "unproven" else None,
        )}
        value = replace(snap.arm.value, gripper=0.076 if tick_number == 0 else 0.047,
                        status={"freshness": "proven", "gripper": rx})
        return replace(snap, arm=replace(snap.arm, value=value))

    loop.parts.hub.snapshot = proven_arm
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    for n in range(10):
        tick(loop, monitor, n)
    assert not future.done
    for n in range(10, 35):
        tick(loop, monitor, n)
    result = future.result(0)
    assert result["status"] == "HELD" and result["reason"] == "reach_timeout"


def test_idle_receipt_gap_discards_the_previous_grip_target():
    loop, motion, source, monitor, _ = setup_monitor()
    loop.receipts = ReceiptLog(loop.clock, maxlen=16)
    motion.bind_receipts(loop.receipts)
    first = source.submit(_chunk(1), IntentToken(0, "action"))
    for n in range(4):
        tick(loop, monitor, n)
    assert first.done
    for n in range(20):
        loop.receipts.skipped(tick=n, source="hold", chunk_id=-1, chunk_index=-1, mode="running", reason="gap")
    monitor.poll()
    second = source.submit(_chunk(1, action_id="second"), IntentToken(0, "second"))
    for n in range(4, 8):
        tick(loop, monitor, n)
    assert second.result(0)["execution"]["account"]["grip_prior"] == "unknown"


def test_final_gripper_supersession_requires_identical_written_replacement():
    class DelayedGripper(Motion):
        previous = None

        def set_target(self, target, ref=None):
            self.hub.q, self.hub.gripper = target.q, target.gripper
            self.receipts.written(ref, "arm")
            if self.previous is not None:
                self.receipts.superseded(self.previous, "gripper")
                self.receipts.written(ref, "gripper")
            self.previous = ref
            return True

    loop, _, source, monitor, _ = setup_monitor(motion_class=DelayedGripper)
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    tick(loop, monitor, 0)
    assert not future.done
    tick(loop, monitor, 1)
    assert not future.done
    tick(loop, monitor, 2)
    assert not future.done
    tick(loop, monitor, 3)
    result = future.result(0)
    assert result["status"] == "COMPLETED"
    assert result["execution"]["account"]["n_grip_written"] == 0
    assert result["execution"]["account"]["grip_state"] == "delivered"


def test_operator_intervention_uses_existing_loop_port():
    loop, _, source = _loop(intervention=ScriptedIntervention({1: ("hold",)}))
    monitor = RPentExecutionMonitor(loop, source, loop.clock, lambda reason: None)
    future = source.submit(_chunk(), IntentToken(0, "action"))
    tick(loop, monitor, 0)
    tick(loop, monitor, 1)
    assert future.result(0)["status"] == "HELD" and future.executed_ticks == 1


def test_rpc_lock_and_frequent_monitor_polling_never_insert_hold_inside_chunk():
    loop, _, source, monitor, _ = setup_monitor()
    chunk = _chunk(12)
    future = source.submit(chunk, IntentToken(0, "action"))
    stop = threading.Event()
    errors = []

    def poll():
        try:
            while not stop.is_set():
                monitor.poll()
                stop.wait(0.0001)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=poll)
    worker.start()
    try:
        with source._lock:
            for number in range(12):
                loop._tick(number, loop.dt, loop.clock.now())
                time.sleep(0.001)
                loop.clock.advance(loop.dt)
        for number in range(12, 15):
            loop._tick(number, loop.dt, loop.clock.now())
            time.sleep(0.001)
            loop.clock.advance(loop.dt)
    finally:
        stop.set()
        worker.join(timeout=1)
    assert not worker.is_alive() and errors == []
    submissions = [e for e in loop.receipts_since(0).events if e.kind == "submit"]
    assert all(e.source == "policy" for e in submissions[:12])
    assert [e.chunk_index for e in submissions[:12]] == list(range(12))
    monitor.poll()
    assert future.result(0)["status"] == "COMPLETED"


def test_delayed_worker_can_use_a_fresh_sample_captured_inside_reach_window():
    loop, _, source, monitor, _ = setup_monitor(reach_params=ReachParams(t_reach_s=0.12))
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    tick(loop, monitor, 0)
    tick(loop, monitor, 1)
    loop._tick(2, loop.dt, loop.clock.now())
    loop.clock.advance(0.11)
    monitor.poll()
    assert future.result(0)["status"] == "COMPLETED"


def test_intermediate_gripper_failure_is_reported_without_overriding_final_delivery():
    class OneGripperFailure(Motion):
        def set_target(self, target, ref=None):
            self.targets.append(target)
            self.hub.q = target.q
            self.receipts.written(ref, "arm")
            if len(self.targets) > 1:
                self.hub.gripper = target.gripper
                self.receipts.written(ref, "gripper")
            return True

    loop, _, source, monitor, _ = setup_monitor(motion_class=OneGripperFailure)
    future = source.submit(_chunk(2), IntentToken(0, "action"))
    for number in range(5):
        tick(loop, monitor, number)
    result = future.result(0)
    assert result["status"] == "COMPLETED"
    assert result["execution"]["account"]["n_grip_written"] == 1
    assert result["execution"]["account"]["grip_state"] == "delivered"


def test_measured_movej_tracking_error_stops_before_the_rest_of_the_chunk():
    class BlockedArm(Motion):
        def set_target(self, target, ref=None):
            accepted = super().set_target(target, ref=ref)
            self.hub.q = np.zeros(7)
            return accepted

    loop, _, source, monitor, holds = setup_monitor(motion_class=BlockedArm)
    positions = np.zeros((12, 7))
    positions[:, 0] = 0.3
    chunk = AbsoluteJointChunk(positions, np.full(12, 0.02), action_id="blocked")
    future = source.submit(chunk, IntentToken(0, "blocked"))
    tick(loop, monitor, 0)
    tick(loop, monitor, 1)
    for _ in range(10):
        monitor.poll()
    assert not future.done
    tick(loop, monitor, 2)
    assert not future.done
    tick(loop, monitor, 3)
    result = future.result(0)
    assert result["status"] == "HELD" and result["reason"] == "tracking_error"
    assert result["executed_ticks"] < 12
    assert result["tracking_error"]["max_error_rad"] == pytest.approx(0.3)
    assert result["execution"]["reach"] == "not_reached" and holds == ["tracking_error"]


def test_first_gripper_command_without_motion_never_becomes_contact_success():
    class NotMoving(Motion):
        def set_target(self, target, ref=None):
            old = self.hub.gripper
            accepted = super().set_target(target, ref=ref)
            self.hub.gripper = old
            return accepted

    loop, _, source, monitor, _ = setup_monitor(motion_class=NotMoving)
    future = source.submit(_chunk(1), IntentToken(0, "action"))
    for number in range(14):
        tick(loop, monitor, number)
        if future.done:
            break
    result = future.result(0)
    assert result["status"] == "HELD" and result["reason"] == "grip_not_moving"
    assert result["execution"]["reach"] == "not_reached"
