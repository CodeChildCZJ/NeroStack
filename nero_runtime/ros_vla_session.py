# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One operation owns standard JTC goals and a committed execution clock."""

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from uuid import uuid4

import numpy as np

from nero_runtime.ros_motion import ARM_JOINTS
from nero_runtime.ros_vla_stream import RosTimeMapping


@dataclass
class GoalRecord:
    token: object
    result: object
    name: str
    replaced: bool = False
    result_received_monotonic_s: float | None = None

    def __post_init__(self):
        self.result.add_done_callback(self._received)

    def _received(self, _future):
        self.result_received_monotonic_s = time.monotonic()


class _AcceptanceWindowTooShort(Exception):
    """No goal in this dispatch has been submitted yet."""


class VlaExecution:
    """Shared first/replacement/late-restart path, under the operation lock."""

    def __init__(self, motion, epoch, *, delay_max_s, tolerance_rad):
        self.motion, self.epoch = motion, epoch
        self.delay, self.tolerance = delay_max_s, tolerance_rad
        self.planner = motion._vla_planner()
        self.current = self.clock = self.anchor_ns = None
        self.current_records, self.records = [], []
        self.progress_s = 0.0
        self.mode = False
        self.generation = motion._gate.get("generation") if self.topics else None
        self.plan_id = 0
        self.admissions, self.expired, self.dropped, self.late_restarts = [], 0, 0, 0
        self.settled_at = None
        self.dispatch_attempted = False
        self.known_goal_ids = {"arm": set(), "gripper": set()}
        self.planning_latencies_s = deque(maxlen=64)
        self.dispatch_latencies_s = deque(maxlen=64)
        self._acceptance_lock = threading.Lock()
        self._acceptance_samples = {
            name: deque([{"sample_s": 0.12}], maxlen=32) for name in ("arm", "gripper")
        }
        self._acceptance_events, self._admission_events = [], []
        self._admission_late = False
        self.chunk_timings, self.endpoint_diagnostics = [], []
        self._active_timing = None
        # Short Agent calls share startup measurements until control state changes.
        key = (epoch, self.generation, motion.config)
        with motion._condition:
            history = getattr(motion, "_vla_startup_history", None)
            if history is None or history["key"] != key:
                history = {
                    "key": key,
                    "lock": threading.Lock(),
                    "planning": deque(maxlen=64),
                    "acceptance": deque(maxlen=128),
                    "force_upper": False,
                }
                motion._vla_startup_history = history
            self._startup_history = history

    def acceptance_tail_s(self):
        with self._acceptance_lock:
            return max(
                sample["sample_s"]
                for samples in self._acceptance_samples.values()
                for sample in samples
            )

    def acceptance_timing(self):
        with self._acceptance_lock:
            return {
                "window": 32,
                "cold_seed_s": 0.12,
                "acceptance": [dict(item) for item in self._acceptance_events],
                "admission": [dict(item) for item in self._admission_events],
            }

    def _acceptance_admissible(self, plan, *, first):
        tail = self.acceptance_tail_s()
        remaining = (plan.switch_ns - self.now_ns()) / 1e9
        event = {
            "first": first,
            "remaining_s": remaining,
            "acceptance_tail_s": tail,
            "required_s": 0.01 + tail,
            "allowed": remaining >= 0.01 + tail,
        }
        self._admission_events.append(event)
        self._admission_late = not event["allowed"]
        return event["allowed"]

    def _acceptance_sample(self, event, *, lower_bound_s=0.0, wait_error=None):
        elapsed = (time.monotonic_ns() - event["start_ns"]) / 1e9
        with self._acceptance_lock:
            event["sample_s"] = max(event.get("sample_s", 0.0), elapsed, lower_bound_s)
            if wait_error is not None:
                event.setdefault("wait_error", wait_error)
                event["censored"] = True
            if not event.get("sampled"):
                self._acceptance_samples[event["controller"]].append(event)
                event["sampled"] = True
            sample = event["sample_s"]
        with self._startup_history["lock"]:
            self._startup_history["acceptance"].append(sample)

    def _track_acceptance(self, pending, event):
        def completed(future):
            elapsed = (time.monotonic_ns() - event["start_ns"]) / 1e9
            try:
                outcome = "accepted" if future.result().accepted else "rejected"
            except Exception:
                outcome = "error"
            with self._acceptance_lock:
                event.update(outcome=outcome, callback_s=elapsed)
            self._acceptance_sample(
                event,
                lower_bound_s=event["wait_upper_s"] if outcome != "accepted" else 0,
                wait_error=outcome if outcome != "accepted" else None,
            )

        pending.add_done_callback(completed)
        return event

    def timing_allowance_s(self):
        return self.motion.config.vla_timing_margin_s + sum(
            float(np.quantile(values, 0.99)) if values else 0.0
            for values in (self.planning_latencies_s, self.dispatch_latencies_s)
        )

    def lead_s(self):
        config = self.motion.config
        if not config.vla_adaptive_lead:
            return config.vla_start_delay_s
        return float(
            np.clip(
                self.timing_allowance_s(), config.vla_lead_min_s, config.vla_lead_max_s
            )
        )

    def first_lead_s(self):
        config, history = self.motion.config, self._startup_history
        upper = config.vla_start_delay_s
        with history["lock"]:
            planning = list(history["planning"])
            acceptance = list(history["acceptance"])
            cold = history["force_upper"] or len(planning) < 5 or len(acceptance) < 10
        if not config.vla_adaptive_first_lead or cold:
            return upper
        estimate = (
            float(np.quantile(planning, 0.99))
            + max(self.acceptance_tail_s(), max(acceptance))
            + 0.01
            + config.vla_timing_margin_s
        )
        return float(np.clip(estimate, min(config.vla_first_lead_min_s, upper), upper))

    def _plan(self, method, *args, **kwargs):
        started = time.monotonic()
        try:
            return method(*args, **kwargs)
        finally:
            elapsed = time.monotonic() - started
            self.planning_latencies_s.append(elapsed)
            with self._startup_history["lock"]:
                self._startup_history["planning"].append(elapsed)

    @property
    def topics(self):
        return self.motion.config.expected_hardware_mode == "topics"

    def now_ns(self):
        return time.monotonic_ns() - self.anchor_ns

    def capture_progress(self, capture_monotonic_s):
        if self.current is None:
            return self.progress_s
        when = round(capture_monotonic_s * 1e9) - self.anchor_ns
        if when < self.current.arm.start_ns or when > self.now_ns() + 10_000_000:
            raise RuntimeError("policy_capture_outside_committed_plan_clock")
        return self.current.progress(when)

    def frozen_prefix(self, capture_monotonic_s):
        if self.current is None:
            return {
                "plan_id": self.plan_id,
                "observed_execution_s": self.progress_s,
                "rows": [],
                "committed_commands": [],
            }
        rows = []
        segments = self.current.progress_references
        for index, (start, reference) in enumerate(segments):
            end = segments[index + 1][0] if index + 1 < len(segments) else math.inf
            for t, e, q in zip(reference.t[1:], reference.e[1:], reference.q[1:]):
                when = self.current.origin_ns + round(float(t) * 1e9)
                if start <= when < end:
                    rows.append(
                        {
                            "execution_s": float(e),
                            "host_monotonic_s": (self.anchor_ns + when) / 1e9,
                            "arm_reference_rad": q.tolist(),
                            "source": "retimed_model_reference",
                        }
                    )
        captured_ns = round(capture_monotonic_s * 1e9) - self.anchor_ns
        commands = [
            {
                "execution_s": self.current.progress(knot.time_ns),
                "host_monotonic_s": (self.anchor_ns + knot.time_ns) / 1e9,
                "arm_position_rad": list(knot.state.position),
                "arm_velocity_rad_s": list(knot.state.velocity),
                "arm_acceleration_rad_s2": list(knot.state.acceleration),
                "gripper_width_m": self.current.gripper.sample(knot.time_ns),
            }
            for knot in self.current.arm.knots
            if knot.time_ns >= captured_ns
        ]
        return {
            "plan_id": self.plan_id,
            "observed_execution_s": self.capture_progress(capture_monotonic_s),
            "rows": rows,
            "committed_commands": commands,
            "frozen_until_inference_reply": True,
            "freeze_ends_on_stop": True,
            "endpoint_held_after_plan_end": True,
            "committed_end_monotonic_s": (self.anchor_ns + self.current.arm.end_ns)
            / 1e9,
        }

    def _mode(self, enabled):
        if not self.topics:
            return
        from std_srvs.srv import SetBool

        if not self.motion._gate_vla.wait_for_service(timeout_sec=0.5):
            raise RuntimeError("vla_mode_service_unavailable")
        self.mode = True
        response = self.motion._wait(
            self.motion._gate_vla.call_async(SetBool.Request(data=enabled)), 0.5
        )
        if not response.success:
            if enabled:
                self.mode = False
            else:
                self.motion._uncertain = True
                raise RuntimeError("vla_mode_exit_unconfirmed")
            raise RuntimeError(
                f"vla_mode_{'entry' if enabled else 'exit'}_rejected:{response.message}"
            )
        self.mode = enabled

    def _measured(self):
        values = self.motion.joints()
        if self.topics:
            with self.motion._condition:
                values = dict(self.motion._hardware_values)
        return [values[name] for name in (*ARM_JOINTS, "gripper")]

    def _check_control_state(self):
        if self.motion.epoch() != self.epoch or self.motion._closed:
            raise RuntimeError("stopped_during_vla_execution")
        self.motion.joints()
        for name, active in getattr(self.motion, "_controller_goal_ids", {}).items():
            if active - self.known_goal_ids[name]:
                self.motion._uncertain = True
                raise RuntimeError("vla_preempted_by_external_goal")
        if self.topics and (
            not self.motion._gate.get("enabled")
            or not self.motion._gate.get("arm_position_command_only")
            or time.monotonic() - self.motion._gate_time
            > self.motion.config.state_max_age_s
            or self.motion._gate.get("generation") != self.generation
        ):
            raise RuntimeError("hardware_command_gate_closed_stale_or_changed")

    def poll(self):
        self._check_control_state()
        if self.current is not None:
            self.clock.check_anchor(
                self.now_ns(),
                self.motion.node.get_clock().now().nanoseconds,
                max_skew_ns=10_000_000,
            )
            self.progress_s = max(self.progress_s, self.current.progress(self.now_ns()))
        for record in tuple(self.records):
            if not record.result.done():
                continue
            response = record.result.result()
            success = response.status == 4 and response.result.error_code == 0
            expected_cancel = record.replaced and response.status == 5
            if not (success or expected_cancel):
                raise RuntimeError(f"vla_goal_failed:{record.name}:{response.status}")
            if (
                record in self.current_records
                and record.name == "arm"
                and self.now_ns() + 10_000_000 < self.current.arm.end_ns
            ):
                raise RuntimeError("vla_goal_completed_before_reference_end")
            with self.motion._condition:
                self.motion._active.pop(record.token, None)
            self.records.remove(record)

    def goals_done(self):
        self.poll()
        return self.current is not None and all(
            record.result.done() for record in self.current_records
        )

    def _stationary(self):
        return self.motion.wait_stationary(
            time.monotonic()
            - self.motion.config.stationary_window_s
            - 0.1
            - (self.delay or 0)
            - self.motion.config.stationary_extra_delay_s,
            delay_max_s=self.delay,
            tolerance_rad=self.tolerance,
        )

    def submit(self, actions, *, e_obs):
        self.poll()
        rows = np.asarray(actions, dtype=float)
        row_e = float(e_obs) + np.arange(1, len(rows) + 1) / 30
        first = self.current is None or self.goals_done()
        prefix_ns = round((self.first_lead_s() if first else self.lead_s()) * 1e9)
        timing = {
            "attempt": len(self.chunk_timings) + 1,
            "first": first,
            "requested_rows": len(rows),
            "prefix_s": prefix_ns / 1e9,
            "state": "PLANNING",
        }
        self.chunk_timings.append(timing)
        if first:
            if self.current is not None:
                self.finish()
            keep = row_e > self.progress_s + 1e-12
            dropped = int(len(rows) - np.count_nonzero(keep))
            if not np.any(keep):
                timing["state"] = "EXPIRED"
                self.dropped += dropped
                self.expired += 1
                return {"state": "EXPIRED", "dropped_rows": dropped}
            began = time.monotonic()
            self._stationary()
            timing["stationary_before_s"] = time.monotonic() - began
            plan = self._plan(
                self.planner.first,
                rows[keep],
                self._measured(),
                message_start_ns=0,
                switch_ns=prefix_ns,
                e_obs=self.progress_s,
                row_e=row_e[keep],
            )
            if dropped:
                self.late_restarts += 1
        else:
            now = self.now_ns()
            switch = (
                math.ceil((now + prefix_ns) / self.planner.tick_ns)
                * self.planner.tick_ns
            )
            result = self._plan(
                self.planner.replace,
                self.current,
                rows,
                self._measured(),
                e_obs=e_obs,
                message_start_ns=max(self.current.arm.start_ns, now - 50_000_000),
                switch_ns=switch,
            )
            if result.expired:
                timing["state"] = "EXPIRED"
                self.expired += 1
                self.dropped += result.dropped_rows
                return {"state": "EXPIRED", "dropped_rows": result.dropped_rows}
            plan, dropped = result.plan, result.dropped_rows
        timing["planning_s"] = self.planning_latencies_s[-1]
        timing["planned_execution_s"] = (plan.arm.end_ns - plan.switch_ns) / 1e9
        started = time.monotonic()
        try:
            admitted = self._dispatch(plan, first=first)
        except Exception as error:
            timing.update(state="FAILED", reason=str(error))
            raise
        finally:
            elapsed = time.monotonic() - started
            self.dispatch_latencies_s.append(elapsed)
            timing["dispatch_s"] = elapsed
        if admitted:
            timing["state"] = "ACCEPTED"
            self._active_timing = timing
            with self._startup_history["lock"]:
                self._startup_history["force_upper"] = False
            self.dropped += dropped
            return {
                "state": "ACCEPTED",
                "dropped_rows": dropped,
                "plan_id": self.plan_id,
            }
        result = {"state": "LATE", "dropped_rows": 0}
        timing["state"] = "LATE"
        if self._admission_late:
            result["reason"] = "acceptance_window_insufficient"
            with self._startup_history["lock"]:
                self._startup_history["force_upper"] = True
        return result

    def _dispatch(self, plan, *, first):
        from control_msgs.action import FollowJointTrajectory
        from unique_identifier_msgs.msg import UUID

        self._admission_late = False
        unanchored = RosTimeMapping(0, 1)
        goals = {name: FollowJointTrajectory.Goal() for name in ("arm", "gripper")}
        goals["arm"].trajectory = plan.arm.to_ros_message(ARM_JOINTS, unanchored)
        goals["gripper"].trajectory = plan.gripper.to_ros_message(unanchored)
        for name in goals:
            if not self.motion._actions[name].wait_for_server(
                timeout_sec=self.motion.config.timeout_s
            ):
                raise TimeoutError(f"ROS action unavailable: {name}")
        if first:
            self._mode(True)
            self.anchor_ns = time.monotonic_ns()
            self.clock = RosTimeMapping(
                0, self.motion.node.get_clock().now().nanoseconds
            )
        else:
            self._mode(True)

        def check():
            self._check_control_state()
            plan.check_dispatch(
                self.clock,
                monotonic_ns=self.now_ns(),
                ros_ns=self.motion.node.get_clock().now().nanoseconds,
                min_lead_ns=10_000_000,
                max_skew_ns=10_000_000,
            )

        try:
            check()
        except ValueError as error:
            if str(error) == "replacement dispatch window exhausted":
                self._admission_late = True
            if first:
                self._mode(False)
            return False
        old = list(self.current_records)
        submissions, records = [], []
        try:
            for name, goal in goals.items():
                stamp = self.clock.to_ros_ns(plan.arm.start_ns)
                (
                    goal.trajectory.header.stamp.sec,
                    goal.trajectory.header.stamp.nanosec,
                ) = divmod(stamp, 1_000_000_000)
                with self.motion._condition:
                    try:
                        check()
                    except ValueError as error:
                        if (
                            not submissions
                            and str(error) == "replacement dispatch window exhausted"
                        ):
                            self._admission_late = True
                            raise _AcceptanceWindowTooShort from error
                        raise
                    if self.motion.epoch() != self.epoch or self.motion._closed:
                        raise RuntimeError("stopped_before_vla_submission")
                    goal_id = UUID(uuid=list(uuid4().bytes))
                    if not submissions and not self._acceptance_admissible(
                        plan, first=first
                    ):
                        raise _AcceptanceWindowTooShort
                    self.known_goal_ids[name].add(bytes(goal_id.uuid))
                    self.dispatch_attempted = True
                    started_ns = time.monotonic_ns()
                    timing = {
                        "controller": name,
                        "first": first,
                        "start_ns": started_ns,
                        "wait_upper_s": max(
                            0.0,
                            (plan.switch_ns - self.now_ns() - 10_000_000) / 1e9,
                        ),
                    }
                    with self._acceptance_lock:
                        self._acceptance_events.append(timing)
                    try:
                        pending = self.motion._actions[name].send_goal_async(
                            goal, goal_uuid=goal_id
                        )
                    except Exception:
                        self.motion._uncertain = True
                        self._acceptance_sample(
                            timing,
                            lower_bound_s=timing["wait_upper_s"],
                            wait_error="submission_error",
                        )
                        raise
                    self.motion._pending[pending] = name
                    self._track_acceptance(pending, timing)
                    submissions.append((pending, name, timing))
            for pending, name, timing in submissions:
                wait_s = max(0.0, (plan.switch_ns - self.now_ns() - 10_000_000) / 1e9)
                phase = "first" if first else "replacement"
                try:
                    if wait_s == 0.0 and not pending.done():
                        raise TimeoutError("acceptance_budget_exhausted")
                    handle = self.motion._wait(pending, wait_s)
                except TimeoutError as error:
                    reason = (
                        "acceptance_budget_exhausted"
                        if wait_s == 0.0
                        else "goal_acceptance_timeout"
                    )
                    self._acceptance_sample(
                        timing,
                        lower_bound_s=max(wait_s, timing["wait_upper_s"]),
                        wait_error=reason,
                    )
                    elapsed = (time.monotonic_ns() - timing["start_ns"]) / 1e9
                    raise TimeoutError(
                        f"vla_{reason}:{phase}:{name}:"
                        f"budget_s={wait_s:.6f}:elapsed_s={elapsed:.6f}"
                    ) from error
                except Exception:
                    self._acceptance_sample(
                        timing,
                        lower_bound_s=max(wait_s, timing["wait_upper_s"]),
                        wait_error="acceptance_error",
                    )
                    raise
                if not handle.accepted:
                    with self.motion._condition:
                        self.motion._pending.pop(pending, None)
                    raise RuntimeError(f"vla_goal_rejected:{name}")
                result = handle.get_result_async()
                with self.motion._condition:
                    self.motion._active[pending] = (handle, result, name)
                    self.motion._pending.pop(pending, None)
                record = GoalRecord(pending, result, name)
                records.append(record)
                self.records.append(record)
            check()
            if self.motion.epoch() != self.epoch:
                raise RuntimeError("stopped_during_vla_admission")
            for record in old:
                record.replaced = True
            self.current, self.current_records = plan, records
            self.plan_id += 1
            self.admissions.append(
                {
                    "plan_id": self.plan_id,
                    "first": first,
                    "accepted_goals": len(records),
                    "rows_clipped": plan.rows_clipped,
                    "gripper_rows_clipped": plan.gripper_rows_clipped,
                    "limit_clamped": plan.limit_clamped,
                    "dropped_rows": plan.dropped_rows,
                }
            )
            self.poll()
            return True
        except _AcceptanceWindowTooShort:
            if first:
                self._mode(False)
            return False
        except Exception:
            # Any accepted replacement can already have preempted the old goal.
            # Leave the condition lock before stop waits for executor callbacks.
            if self.dispatch_attempted:
                self.motion.stop()
            raise

    def finish(self):
        if self.current is None:
            return self.settled_at
        began = time.monotonic()
        timing = self._active_timing
        deadline = (
            time.monotonic()
            + self.motion.config.timeout_s
            + max(0.0, (self.current.arm.end_ns - self.now_ns()) / 1e9)
        )
        while not self.goals_done() or self.records:
            if time.monotonic() >= deadline:
                raise TimeoutError("vla_finish_timeout")
            time.sleep(0.01)
        ended = time.monotonic()
        if timing is not None:
            switch = (self.anchor_ns + self.current.switch_ns) / 1e9
            end = (self.anchor_ns + self.current.arm.end_ns) / 1e9
            timing.update(
                prefix_wait_s=max(0.0, min(ended, switch) - began),
                execution_wait_s=max(0.0, min(ended, end) - max(began, switch)),
                endpoint_result_wait_s=max(0.0, ended - max(began, end)),
            )
        if self.topics:
            from control_msgs.action import FollowJointTrajectory

            goal = FollowJointTrajectory.Goal()
            goal.trajectory = self.current.arm.to_ros_message(ARM_JOINTS, self.clock)
            if not self.motion._measured_endpoint(goal.trajectory):
                try:
                    diagnostic = self.motion.endpoint_diagnostic(goal.trajectory)
                    diagnostic["jtc_results"] = [
                        {
                            "controller": record.name,
                            "status": record.result.result().status,
                            "error_code": record.result.result().result.error_code,
                            "result_received_monotonic_s": record.result_received_monotonic_s,
                            "feedback_minus_result_received_s": (
                                diagnostic["feedback_received_monotonic_s"]
                                - record.result_received_monotonic_s
                                if record.result_received_monotonic_s is not None
                                else None
                            ),
                        }
                        for record in self.current_records
                    ]
                    self.endpoint_diagnostics.append(diagnostic)
                except Exception as error:
                    self.endpoint_diagnostics.append({"diagnostic_error": str(error)})
                raise RuntimeError("vla_measured_endpoint_not_reached")
        if timing is not None:
            timing["endpoint_check_s"] = time.monotonic() - ended
        began = time.monotonic()
        self.settled_at = self.motion.wait_stationary(
            time.monotonic(),
            delay_max_s=self.delay,
            tolerance_rad=self.tolerance,
        )
        if timing is not None:
            timing["stationary_after_s"] = time.monotonic() - began
        self.progress_s = max(self.progress_s, self.current.reference.e_end)
        began = time.monotonic()
        self._mode(False)
        if timing is not None:
            timing["mode_exit_s"] = time.monotonic() - began
            timing["state"] = "COMPLETED"
        self._active_timing = None
        self.current = None
        self.current_records = []
        return self.settled_at

    def abort(self):
        stopped = self.motion.stop()
        try:
            if self.mode:
                self._mode(False)
        except Exception:
            self.motion._uncertain = True
        return stopped

    def result(self):
        return {
            "ok": True,
            "state": "COMPLETED",
            "execution": "jtc_prefix_suffix",
            "execution_progress_s": self.progress_s,
            "executed_actions": math.ceil(self.progress_s * 30 - 1e-9),
            "action_accounting": "ceil_execution_progress_30hz",
            "admissions": self.admissions,
            "accepted_goals": sum(a["accepted_goals"] for a in self.admissions),
            "dropped_rows": self.dropped,
            "expired_chunks": self.expired,
            "late_restarts": self.late_restarts,
            "stationary_verified": self.settled_at is not None,
            "settled_monotonic_s": self.settled_at,
            "physical_stop_verified": False,
            "acceptance_timing": self.acceptance_timing(),
            "chunk_timings": self.chunk_timings,
            "endpoint_diagnostics": self.endpoint_diagnostics,
        }
