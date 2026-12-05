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

"""Adapt realstack's frozen online tracker to replaceable ROS trajectory plans.

Planning has no ROS, threads or hardware side effects. A replacement is only a
candidate: its caller must check the clock and dispatch deadline immediately
before sending. Failure after either controller accepts a goal requires stopping;
only failures before dispatch can safely retain the previous plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nero_runtime.ros_vla_stream import (
    NANOSECONDS,
    JointState,
    RosTimeMapping,
    TrajectoryKnot,
    TrajectoryWindow,
    _nanoseconds,
)


@dataclass(frozen=True)
class GripperSchedule:
    """Independent width targets, at the arm reference's retimed row times."""

    times_ns: tuple[int, ...]
    widths_m: tuple[float, ...]

    def __post_init__(self):
        times = tuple(_nanoseconds(t, "gripper time") for t in self.times_ns)
        widths = tuple(float(width) for width in self.widths_m)
        if (
            len(times) < 2
            or len(times) != len(widths)
            or any(a >= b for a, b in zip(times, times[1:]))
            or not all(math.isfinite(w) and 0 <= w <= 0.076 for w in widths)
        ):
            raise ValueError("gripper schedule needs ordered times and legal widths")
        object.__setattr__(self, "times_ns", times)
        object.__setattr__(self, "widths_m", widths)

    def sample(self, time_ns):
        time_ns = _nanoseconds(time_ns, "gripper time")
        relative = [(t - self.times_ns[0]) / NANOSECONDS for t in self.times_ns]
        return float(
            np.interp(
                (time_ns - self.times_ns[0]) / NANOSECONDS, relative, self.widths_m
            )
        )

    def replace_suffix(self, suffix, *, message_start_ns):
        if not self.times_ns[0] <= message_start_ns < suffix.times_ns[0]:
            raise ValueError("gripper replacement must retain an old prefix")
        times = [message_start_ns]
        widths = [self.sample(message_start_ns)]
        for t, width in zip(self.times_ns, self.widths_m):
            if message_start_ns < t < suffix.times_ns[0]:
                times.append(t)
                widths.append(width)
        if not math.isclose(self.sample(suffix.times_ns[0]), suffix.widths_m[0]):
            raise ValueError("gripper replacement position is discontinuous")
        return GripperSchedule((*times, *suffix.times_ns), (*widths, *suffix.widths_m))

    def to_ros_message(self, clock: RosTimeMapping):
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        stamp_ns = clock.to_ros_ns(self.times_ns[0])
        if not 0 < stamp_ns < (2**31) * NANOSECONDS:
            raise ValueError("explicit gripper stamp outside ROS time range")
        message = JointTrajectory()
        message.joint_names = ["gripper"]
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(
            stamp_ns, NANOSECONDS
        )
        for t, width in zip(self.times_ns, self.widths_m):
            duration_ns = t - self.times_ns[0]
            if duration_ns >= (2**31) * NANOSECONDS:
                raise ValueError("gripper duration outside ROS time range")
            point = JointTrajectoryPoint()
            point.positions = [width]
            # Position-only JTC interpolation; no arm Ruckig or width-step gate.
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(
                duration_ns, NANOSECONDS
            )
            message.points.append(point)
        return message


@dataclass(frozen=True)
class VlaPlan:
    """A candidate arm trajectory and separate gripper schedule for one epoch."""

    arm: TrajectoryWindow
    gripper: GripperSchedule
    reference: object
    origin_ns: int
    switch_ns: int
    dropped_rows: int
    rows_clipped: int
    gripper_rows_clipped: int
    limit_clamped: int
    sync_fallbacks: int
    settle_snaps: int
    progress_references: tuple[tuple[int, object], ...]

    def progress(self, time_ns):
        time_ns = _nanoseconds(time_ns, "progress time")
        reference = self.progress_references[0][1]
        for start_ns, candidate in self.progress_references:
            if start_ns > time_ns:
                break
            reference = candidate
        return reference.e_at((time_ns - self.origin_ns) / NANOSECONDS)

    def check_dispatch(
        self,
        clock: RosTimeMapping,
        *,
        monotonic_ns,
        ros_ns,
        min_lead_ns,
        max_skew_ns,
    ):
        """Check each actual send, not only the time when planning began."""
        now = _nanoseconds(monotonic_ns, "dispatch time")
        lead = _nanoseconds(min_lead_ns, "minimum lead")
        clock.check_anchor(now, ros_ns, max_skew_ns=max_skew_ns)
        if self.arm.start_ns > now or clock.to_ros_ns(self.arm.start_ns) > ros_ns:
            raise ValueError("replacement message starts in the future")
        if self.switch_ns - now < lead:
            raise ValueError("replacement dispatch window exhausted")
        if self.gripper.times_ns[0] != self.arm.start_ns:
            raise ValueError("arm and gripper message clocks differ")


@dataclass(frozen=True)
class VlaReplacement:
    """Expired input leaves the caller's accepted trajectory untouched."""

    plan: VlaPlan | None
    dropped_rows: int
    expired: bool


class VlaPlanner:
    """Reuse OnlineTracker/RetimedReference; do not implement another solver."""

    def __init__(
        self, limits, q_bounds, *, core=None, max_duration_s=30.0, use_length=8
    ):
        if core is None:
            from realstack.control import online_ruckig as core

        bounds = np.asarray(q_bounds, dtype=float)
        if (
            limits.dof != 7
            or bounds.shape != (7, 2)
            or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
        ):
            raise ValueError("VLA requires seven finite ordered arm limits")
        if not math.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError("maximum generation duration must be positive")
        if type(use_length) is not int or use_length not in (8, 10):
            raise ValueError("execution length must be 8 or 10")
        self.use_length = use_length
        self.core, self.limits = core, limits
        self.bounds = bounds.copy()
        self.tick_ns = 10_000_000
        self.max_ticks = math.ceil(max_duration_s * NANOSECONDS / self.tick_ns)

    @classmethod
    def from_firmware(
        cls, runtime, evidence, *, accel=20.0, jerk=800.0, core=None, use_length=8
    ):
        """Use the gate's measured table and SDK speed, never MoveIt speed caps."""
        from nero_runtime.vendor_limits import SDK_REVISION, vla_velocity_caps

        if (
            runtime.get("joint_limits_source") != "firmware_file"
            or evidence.get("sdk_revision") != SDK_REVISION
            or not evidence.get("verified_firmware")
        ):
            raise ValueError("explicit firmware limits and verified SDK are required")
        bounds = runtime.get("joint_limits", {})
        caps = vla_velocity_caps(evidence.get("firmware_motion_limits"), bounds)
        if core is None:
            from realstack.control import online_ruckig as core

        return cls(
            core.Limits(caps, accel, jerk),
            [
                (bounds[f"joint{i}"]["lower"], bounds[f"joint{i}"]["upper"])
                for i in range(1, 8)
            ],
            core=core,
            use_length=use_length,
        )

    def _rows(self, actions, measured):
        """Model gripper is normalized; measured gripper is SDK width in metres."""
        actions = np.asarray(actions, dtype=float)
        measured = np.asarray(measured, dtype=float)
        if (
            actions.ndim != 2
            or actions.shape[1] != 8
            or not 1 <= len(actions) <= self.use_length
            or measured.shape != (8,)
            or not np.isfinite(actions).all()
            or not np.isfinite(measured).all()
        ):
            raise ValueError(
                f"VLA needs one to {self.use_length} finite qpos8 rows and measured qpos8"
            )
        if not 0 <= measured[7] <= 0.1:
            raise ValueError("measured gripper width must remain in [0, 0.1] m")
        if np.any(np.abs(np.diff(actions[:, :7], axis=0)) > math.radians(6) + 1e-12):
            raise ValueError("model arm row jumps more than six degrees")
        if np.any(np.abs(actions[0, :7] - measured[:7]) > 0.5):
            raise ValueError("model first row differs from measured arm by 0.5 rad")
        arm = np.clip(actions[:, :7], self.bounds[:, 0], self.bounds[:, 1])
        clipped = int(np.count_nonzero(np.any(arm != actions[:, :7], axis=1)))
        gripper = np.clip(actions[:, 7], 0, 1)
        return (
            arm,
            gripper * 0.076,
            clipped,
            int(np.count_nonzero(gripper != actions[:, 7])),
        )

    def _generate(self, reference, origin_ns, switch_ns, initial):
        tracker = self.core.OnlineTracker(
            self.limits, self.tick_ns / NANOSECONDS, q_bounds=self.bounds
        )
        # Restore the cached future command state for speculative replacement.
        # Never replace it with measured q or clear its velocity/acceleration.
        tracker.reset(initial.position, initial.velocity, initial.acceleration)
        windows = []
        previous, snaps = initial, 0
        for index in range(self.max_ticks):
            start_ns = switch_ns + index * self.tick_ns
            end_ns = start_ns + self.tick_ns
            t = (end_ns - origin_ns) / NANOSECONDS
            tracker.step(*reference.sample(t))
            window = TrajectoryWindow.from_tick(
                start_ns, tracker.tick_knots(), limits=self.limits
            )
            window, snapped = self._preserve_settle_start(previous, window)
            windows.append(window)
            snaps += snapped
            previous = window.knots[-1].state
            q, v, a = tracker.state
            if (
                t >= reference.t_end
                and np.array_equal(q, reference.last_row)
                and not np.any(v)
                and not np.any(a)
            ):
                return (
                    TrajectoryWindow.concatenate(windows),
                    tracker.limit_clamped,
                    tracker.sync_fallbacks,
                    snaps,
                )
        raise self.core.RuckigFailure("VLA generation did not converge before timeout")

    def _preserve_settle_start(self, previous, window):
        current = window.knots[0].state
        if previous.matches(current):
            return window, 0
        for index in range(len(previous.position)):
            before = tuple(
                getattr(previous, field)[index]
                for field in ("position", "velocity", "acceleration")
            )
            after = tuple(
                getattr(current, field)[index]
                for field in ("position", "velocity", "acceleration")
            )
            if all(
                math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9)
                for a, b in zip(before, after)
            ):
                continue
            # The shared core documents exactly this near-zero numerical snap.
            # Preserve our already cached seam instead of loosening all seams.
            if not (
                abs(before[0] - after[0]) <= self.core.SETTLE_Q * (1 + 1e-6)
                and abs(before[1]) <= self.core.SETTLE_V * (1 + 1e-6)
                and abs(before[2]) <= self.core.SETTLE_A * (1 + 1e-6)
                and after[1] == after[2] == 0.0
            ):
                raise ValueError("generated tick start is discontinuous")
        return TrajectoryWindow(
            (TrajectoryKnot(window.start_ns, previous), *window.knots[1:]),
            quantized_times_ns=window.quantized_times_ns,
        ), 1

    @staticmethod
    def _held_through(trajectory, end_ns):
        if end_ns <= trajectory.end_ns:
            return trajectory
        last = trajectory.knots[-1].state
        if any(last.velocity) or any(last.acceleration):
            raise ValueError("cannot hold an unsettled trajectory endpoint")
        return TrajectoryWindow(
            (
                *trajectory.knots,
                TrajectoryKnot(end_ns, last),
            ),
            quantized_times_ns=trajectory.quantized_times_ns,
        )

    def first(
        self, actions, measured, *, message_start_ns, switch_ns, e_obs=0.0, row_e=None
    ):
        """Start from feedback already proven stationary by the ROS caller."""
        message_start_ns = _nanoseconds(message_start_ns, "message start")
        switch_ns = _nanoseconds(switch_ns, "switch time")
        if message_start_ns >= switch_ns:
            raise ValueError("first message requires a stationary prefix")
        rows, widths, clipped, gripper_clipped = self._rows(actions, measured)
        initial = JointState(measured[:7], (0.0,) * 7, (0.0,) * 7)
        reference = (
            self.core.RetimedReference.first(
                initial.position, rows, self.limits.v, 0.0, e_obs
            )
            if row_e is None
            else self.core.RetimedReference(
                initial.position, rows, row_e, self.limits.v, 0.0, e_obs
            )
        )
        suffix, clamped, fallbacks, snaps = self._generate(
            reference, switch_ns, switch_ns, initial
        )
        prefix = TrajectoryWindow([
            TrajectoryKnot(message_start_ns, initial),
            TrajectoryKnot(switch_ns, initial),
        ])
        # A wider measured opening (up to the 0.1 m stroke) starts the schedule at 0.076 m.
        start_width = min(float(measured[7]), 0.076)
        gripper = self._gripper(reference, widths, switch_ns, start_width)
        gripper = GripperSchedule(
            (message_start_ns, *gripper.times_ns), (start_width, *gripper.widths_m)
        )
        return VlaPlan(
            TrajectoryWindow.concatenate([prefix, suffix]),
            gripper,
            reference,
            switch_ns,
            switch_ns,
            0,
            clipped,
            gripper_clipped,
            clamped,
            fallbacks,
            snaps,
            ((message_start_ns, reference),),
        )

    @staticmethod
    def _gripper(reference, widths, origin_ns, start_width):
        return GripperSchedule(
            tuple(origin_ns + round(t * NANOSECONDS) for t in reference.t),
            (start_width, *widths),
        )

    def replace(
        self,
        current: VlaPlan,
        actions,
        measured,
        *,
        e_obs,
        message_start_ns,
        switch_ns,
    ):
        message_start_ns = _nanoseconds(message_start_ns, "message start")
        switch_ns = _nanoseconds(switch_ns, "switch time")
        if not current.arm.start_ns <= message_start_ns < switch_ns:
            raise ValueError("replacement must preserve a nonempty cached prefix")
        if switch_ns < current.switch_ns:
            raise ValueError("replacement cannot precede the last committed switch")
        if not math.isfinite(e_obs) or e_obs > current.progress(switch_ns) + 1e-12:
            raise ValueError("observation progress cannot lie after the splice")
        rows, widths, clipped, gripper_clipped = self._rows(actions, measured)
        result = current.reference.splice(
            (switch_ns - current.origin_ns) / NANOSECONDS, rows, e_obs
        )
        if result.expired:
            return VlaReplacement(None, result.dropped, True)
        old = self._held_through(current.arm, switch_ns)
        initial = old.sample(switch_ns)
        suffix, clamped, fallbacks, snaps = self._generate(
            result.reference, current.origin_ns, switch_ns, initial
        )
        gripper = self._gripper(
            result.reference,
            widths[result.dropped :],
            current.origin_ns,
            current.gripper.sample(switch_ns),
        )
        plan = VlaPlan(
            old.replace_suffix(suffix, message_start_ns=message_start_ns),
            current.gripper.replace_suffix(gripper, message_start_ns=message_start_ns),
            result.reference,
            current.origin_ns,
            switch_ns,
            result.dropped,
            clipped,
            gripper_clipped,
            clamped,
            fallbacks,
            snaps,
            tuple(
                (start, ref)
                for start, ref in current.progress_references
                if start < switch_ns
            )
            + ((switch_ns, result.reference),),
        )
        return VlaReplacement(plan, result.dropped, False)
