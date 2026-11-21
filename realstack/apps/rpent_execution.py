"""Consume control receipts outside the control thread (D34/D35)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, replace
import math
from typing import Callable

import numpy as np

from realstack.control.receipts import (
    ReachParams, ReachTracker, account_chunk, step_result, tracking_errors, tracking_gate,
)
from realstack.core.clock import Clock
from realstack.core.types import RxEvidence
from realstack.policy.loop import ControlLoop

from .rpent_intent_source import RPentIntentSource


class RPentExecutionMonitor:
    """One worker owns this consumer; no RPC or control thread calls poll()."""

    def __init__(
        self, loop: ControlLoop, source: RPentIntentSource, clock: Clock,
        request_hold: Callable[[str], None], *, execution_timeout_s: float = 5.0,
        max_sensor_age_s: float = 0.25, max_tracking_error_rad: float = math.radians(10),
        tracking_consecutive: int = 3, max_command_lag_rad: float = math.radians(10),
        reach_params: ReachParams = ReachParams(),
    ):
        if clock is not loop.clock:
            raise ValueError("execution monitor must use the control-loop clock")
        for value in (execution_timeout_s, max_sensor_age_s, max_tracking_error_rad, max_command_lag_rad):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("execution monitor bounds must be finite and positive")
        if isinstance(tracking_consecutive, bool) or not isinstance(tracking_consecutive, int) or tracking_consecutive < 1:
            raise ValueError("tracking_consecutive must be a positive integer")
        self.loop, self.source, self.clock = loop, source, clock
        self.request_hold = request_hold
        self.timeout_s, self.max_age_s = execution_timeout_s, max_sensor_age_s
        self.max_error_rad, self.reach_params = max_tracking_error_rad, reach_params
        self.tracking_consecutive = tracking_consecutive
        self.max_command_lag_rad = max_command_lag_rad
        self._tracking_trigger = None
        self._cursor = loop.receipts_next_seq()
        self._pending_id = None
        self._events = []
        self._tracker = None
        self._last_arm_seq = None
        self._last_arm_capture = None
        self._deadline = 0.0
        self._grip_submissions = OrderedDict()
        self._written_grip_target = None
        self._written_grip_stamp = (-math.inf, -1)
        self._pending_prior_grip_target = None
        self._own_grip_submit_seen = False

    def _consume_grip_receipts(self, events, pending) -> None:
        """Carry only written targets across chunks, including foreign/HOLD writes."""
        for event in events:
            if event.kind == "submit":
                if (pending is not None and event.source == "policy" and event.chunk_id == pending.chunk_id
                        and event.target_grip is not None and not self._own_grip_submit_seen):
                    self._pending_prior_grip_target = self._written_grip_target
                    self._own_grip_submit_seen = True
                self._grip_submissions[event.seq] = event.target_grip
                if len(self._grip_submissions) > 4096:
                    self._grip_submissions.popitem(last=False)
            elif event.kind == "written" and event.part == "gripper":
                target = self._grip_submissions.pop(event.ref_seq, None)
                stamp = (event.t, event.seq)
                if stamp >= self._written_grip_stamp:
                    self._written_grip_target = target
                    self._written_grip_stamp = stamp
            elif event.kind == "rejected" or (event.kind == "superseded" and event.part == "gripper"):
                self._grip_submissions.pop(event.ref_seq, None)

    def _finish(self, pending, status, reason, account=None, summary=None):
        result = {"status": status, "reason": reason}
        if self._tracking_trigger is not None:
            result["tracking_error"] = asdict(self._tracking_trigger)
        if account is not None:
            if summary is None:
                summary = step_result(account, pending.execution.expected_ticks, self._tracker)
            if status != "COMPLETED":
                reach = "pending" if reason == "receipts_dropped" else "not_reached"
                summary = replace(summary, reach=reach, stop_reason=reason, done=True, waiting_for=None)
            result["execution"] = asdict(summary)
        self.source.complete(pending.chunk_id, result)
        if status != "COMPLETED":
            self.request_hold(reason)

    def poll(self) -> None:
        self.source.drain_reset()
        batch = self.loop.receipts_since(self._cursor)
        previous_cursor, self._cursor = self._cursor, batch.next_seq
        pending = self.source.pending()
        gap = batch.gap or len(batch.events) != batch.next_seq - previous_cursor or any(
            e.seq != previous_cursor + offset for offset, e in enumerate(batch.events)
        )
        if gap:
            self._grip_submissions.clear()
            self._written_grip_target = self._pending_prior_grip_target = None
            self._written_grip_stamp = (-math.inf, -1)
        if pending is None:
            if not gap:
                self._consume_grip_receipts(batch.events, None)
            self._pending_id, self._events, self._tracker = None, [], None
            return
        now = self.clock.now()
        if pending.chunk_id != self._pending_id:
            self._pending_id, self._events, self._tracker = pending.chunk_id, [], None
            self._last_arm_seq = None
            self._last_arm_capture = None
            self._tracking_trigger = None
            self._deadline = now + self.timeout_s
            self._pending_prior_grip_target = None
            self._own_grip_submit_seen = False
        if gap:
            self._finish(pending, "FAULTED", "receipts_dropped")
            return
        self._consume_grip_receipts(batch.events, pending)
        self._events.extend(batch.events)
        if pending.execution.deadline_monotonic_s is not None:
            self._deadline = min(self._deadline, pending.execution.deadline_monotonic_s)
        if len(self._events) > 32768:
            self._finish(pending, "FAULTED", "receipt_history_limit")
            return
        first_own = next((e.seq for e in self._events if e.source == "policy" and e.chunk_id == pending.chunk_id
                          and e.kind in ("submit", "skipped")), None)
        account = account_chunk(
            (e for e in self._events if first_own is None or e.seq >= first_own),
            pending.chunk_id, prior_grip_target=self._pending_prior_grip_target,
        )
        submissions = [e for e in self._events if e.kind == "submit" and e.source == "policy" and e.chunk_id == pending.chunk_id]
        refs = {e.seq for e in submissions}
        accepted = {e.ref_seq for e in self._events if e.kind == "accepted"}
        resolved = {e.ref_seq for e in self._events if e.kind in ("written", "superseded") and e.part == "arm"}
        pending.execution.note_progress(len(refs & accepted & resolved))
        state = self.loop.parts.safety_state.mode.value.lower()
        active = self.loop.parts.arbiter.active.value
        if state in ("hold", "fault") or active != "policy":
            reason = state if state in ("hold", "fault") else "takeover"
            self._finish(pending, {"fault": "FAULTED", "hold": "HELD", "takeover": "TAKEN_OVER"}[reason], reason, account)
            return
        if account.max_residual_rad is not None and account.max_residual_rad > self.max_command_lag_rad:
            self._finish(pending, "HELD", "command_lag", account)
            return
        samples = [sample for sample in tracking_errors(self._events, max_age_s=self.max_age_s)
                   if 0 <= now - sample.t_capture <= self.max_age_s]
        self._tracking_trigger = tracking_gate(samples, self.max_error_rad, self.tracking_consecutive)
        if self._tracking_trigger is not None:
            self._finish(pending, "HELD", "tracking_error", account)
            return
        summary = step_result(account, pending.execution.expected_ticks, self._tracker)
        if not summary.done and summary.waiting_for == "awaiting_reach" and self._tracker is None:
            last = submissions[-1]
            self._tracker = ReachTracker(
                last.target_q, last.target_grip, account.t_delivered, self.reach_params,
                t_deadline=self._deadline, grip_before=account.grip_before_change,
            )
        if self._tracker is not None:
            if not self._feed_snapshot(pending, now, account):
                return
        summary = step_result(
            account, pending.execution.expected_ticks, self._tracker,
            now=now, execution_deadline=self._deadline,
        )
        if summary.done:
            success = summary.reach in ("reached", "blocked_contact")
            fault = summary.stop_reason in ("chunk_index_mismatch", "write_rejected", "steps_not_executed")
            status = "COMPLETED" if success else "FAULTED" if fault else "HELD"
            self._finish(pending, status, summary.stop_reason, account, summary)
        elif self._tracker is not None and now > self._tracker.t_start + self.reach_params.t_reach_s + self.max_age_s:
            self._finish(pending, "HELD", "reach_timeout", account)

    def _feed_snapshot(self, pending, now, account) -> bool:
        snapshot = self.loop.latest_snapshot()
        if snapshot is None or (self._last_arm_seq is not None and snapshot.arm.seq <= self._last_arm_seq):
            return True
        arm = snapshot.arm
        self._last_arm_seq = arm.seq
        age = now - arm.t_capture
        if not math.isfinite(age) or not 0 <= age <= self.max_age_s or arm.t_capture <= self._tracker.t_start:
            return True
        if self._last_arm_capture is not None and arm.t_capture <= self._last_arm_capture:
            return True
        self._last_arm_capture = arm.t_capture
        q = np.asarray(arm.value.q, dtype=float)
        grip = arm.value.gripper
        if q.shape != (7,) or not np.isfinite(q).all() or (grip is not None and not math.isfinite(grip)):
            self._finish(pending, "FAULTED", "invalid_measured_state", account)
            return False
        grip_t = None
        if getattr(self.loop.parts.hub, "rx_gating", False):
            status = arm.value.status
            if status.get("freshness") != "proven":
                return True
            gripper_status = status.get("gripper", {})
            evidence = gripper_status.get("rx")
            if (isinstance(evidence, RxEvidence) and evidence.state == "proven"
                    and evidence.t_rx is not None and math.isfinite(evidence.t_rx)
                    and 0 <= now - evidence.t_rx <= self.max_age_s):
                grip_t = evidence.t_rx
            else:
                # None would enable legacy de-duplication, so withhold unproven widths.
                grip = None
        self._tracker.feed(arm.seq, arm.t_capture, q, grip, grip_t=grip_t)
        return True
