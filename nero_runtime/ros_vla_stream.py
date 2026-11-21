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

"""Preserve generated motion while preparing Humble JTC trajectory replacements.

The shared realstack generator owns Ruckig and its phase boundaries. This module
stores those boundaries and uses SciPy's Hermite interpolation to cut and splice
them. ROS messages are imported only when serializing an attached trajectory.
"""

from __future__ import annotations

import math
import operator
from bisect import bisect_left
from dataclasses import dataclass, field

NANOSECONDS = 1_000_000_000


def _nanoseconds(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer timestamp")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer timestamp") from error
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


@dataclass(frozen=True)
class JointState:
    """An immutable generated joint state, separate from measured feedback."""

    position: tuple[float, ...]
    velocity: tuple[float, ...]
    acceleration: tuple[float, ...]

    def __post_init__(self):
        for name in ("position", "velocity", "acceleration"):
            vector = tuple(float(value) for value in getattr(self, name))
            if not vector or not all(math.isfinite(value) for value in vector):
                raise ValueError(f"{name} must contain finite joint values")
            object.__setattr__(self, name, vector)
        if len({len(self.position), len(self.velocity), len(self.acceleration)}) != 1:
            raise ValueError("position, velocity and acceleration must match")

    def matches(self, other: JointState) -> bool:
        """Compare seam states with numerical, rather than tracking, tolerances."""
        return len(self.position) == len(other.position) and all(
            math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-9)
            for component in ("position", "velocity", "acceleration")
            for left, right in zip(getattr(self, component), getattr(other, component))
        )


@dataclass(frozen=True)
class TrajectoryKnot:
    """A generated phase boundary at an absolute monotonic timestamp."""

    time_ns: int
    state: JointState

    def __post_init__(self):
        object.__setattr__(self, "time_ns", _nanoseconds(self.time_ns, "time_ns"))


def _subnanosecond_match(left, right, duration, limits):
    """Bound representational loss by the generator's actual derivative limits."""
    if limits is None or not 0 < duration < 1 / NANOSECONDS:
        return False
    derivatives = (limits.v, limits.a, limits.j)
    if any(len(values) != len(left.position) for values in derivatives):
        return False
    for component, caps in zip(("position", "velocity", "acceleration"), derivatives):
        for a, b, cap in zip(getattr(left, component), getattr(right, component), caps):
            if not math.isfinite(cap) or cap <= 0 or abs(a - b) > cap * duration + 1e-9:
                return False
    return True


@dataclass(frozen=True, init=False)
class TrajectoryWindow:
    """A bounded snapshot of a generated trajectory, including phase boundaries."""

    knots: tuple[TrajectoryKnot, ...]
    times_ns: tuple[int, ...]
    dof: int
    quantized_times_ns: tuple[int, ...]
    _curve: object = field(repr=False, compare=False)

    def __init__(self, knots, *, quantized_times_ns=()):
        object.__setattr__(self, "knots", tuple(knots))
        if len(self.knots) < 2:
            raise ValueError("a trajectory needs at least two distinct times")
        object.__setattr__(
            self, "times_ns", tuple(point.time_ns for point in self.knots)
        )
        if any(left >= right for left, right in zip(self.times_ns, self.times_ns[1:])):
            raise ValueError("trajectory timestamps must strictly increase")
        dofs = {len(point.state.position) for point in self.knots}
        if len(dofs) != 1:
            raise ValueError("trajectory joint dimensions must match")
        object.__setattr__(self, "dof", dofs.pop())
        quantized = tuple(
            _nanoseconds(t, "quantized phase time") for t in quantized_times_ns
        )
        if any(not self.start_ns <= t <= self.end_ns for t in quantized):
            raise ValueError("quantized phase outside trajectory")
        object.__setattr__(self, "quantized_times_ns", quantized)
        # Intermediate tick/concatenation windows usually only copy knots.
        # Build each unchanged SciPy polynomial only if that phase is sampled.
        object.__setattr__(self, "_curve", [None] * (len(self.knots) - 1))

    @property
    def start_ns(self):
        return self.times_ns[0]

    @property
    def end_ns(self):
        return self.times_ns[-1]

    @property
    def quantized_phase_cuts(self):
        return len(self.quantized_times_ns)

    def sample(self, time_ns: int) -> JointState:
        """Sample the same quintic Hermite representation used by JTC."""
        time_ns = _nanoseconds(time_ns, "time_ns")
        if not self.start_ns <= time_ns <= self.end_ns:
            raise ValueError("sample outside cached trajectory")
        index = bisect_left(self.times_ns, time_ns)
        if self.times_ns[index] == time_ns:
            return self.knots[index].state
        left = self.knots[index - 1]
        relative = (time_ns - left.time_ns) / NANOSECONDS
        curve = self._curve[index - 1]
        if curve is None:
            from scipy.interpolate import BPoly

            right = self.knots[index]
            duration = (right.time_ns - left.time_ns) / NANOSECONDS
            delta = [b - a for a, b in zip(left.state.position, right.state.position)]
            # Retain local time and position origins to protect small v/a.
            curve = BPoly.from_derivatives(
                [0.0, duration],
                [
                    [[0.0] * self.dof, left.state.velocity, left.state.acceleration],
                    [delta, right.state.velocity, right.state.acceleration],
                ],
                extrapolate=False,
            )
            self._curve[index - 1] = curve
        position = [a + b for a, b in zip(left.state.position, curve(relative))]
        return JointState(position, curve(relative, nu=1), curve(relative, nu=2))

    def slice(self, start_ns: int, end_ns: int) -> TrajectoryWindow:
        """Cut a window while retaining every original interior phase boundary."""
        start_ns = _nanoseconds(start_ns, "start_ns")
        end_ns = _nanoseconds(end_ns, "end_ns")
        if not self.start_ns <= start_ns < end_ns <= self.end_ns:
            raise ValueError("slice outside cached trajectory or empty")
        return TrajectoryWindow(
            [TrajectoryKnot(start_ns, self.sample(start_ns))]
            + [point for point in self.knots if start_ns < point.time_ns < end_ns]
            + [TrajectoryKnot(end_ns, self.sample(end_ns))],
            quantized_times_ns=(
                t for t in self.quantized_times_ns if start_ns <= t <= end_ns
            ),
        )

    def replace_suffix(
        self, suffix: TrajectoryWindow, *, message_start_ns: int
    ) -> TrajectoryWindow:
        """Build one replacement message with an unchanged prefix and C2 seam."""
        if not self.sample(suffix.start_ns).matches(suffix.knots[0].state):
            raise ValueError("trajectory splice is discontinuous")
        prefix = self.slice(message_start_ns, suffix.start_ns)
        return TrajectoryWindow(
            prefix.knots + suffix.knots[1:],
            quantized_times_ns=prefix.quantized_times_ns + suffix.quantized_times_ns,
        )

    @classmethod
    def from_tick(cls, start_ns: int, tick, *, limits=None) -> TrajectoryWindow:
        """Copy one shared-generator tick, including its internal phase cuts."""
        start_ns = _nanoseconds(start_ns, "start_ns")
        offsets = tuple(float(offset) for offset in tick.offsets)
        if (
            len(offsets) < 2
            or offsets[0] != 0.0
            or not all(math.isfinite(offset) and offset >= 0 for offset in offsets)
            or any(left >= right for left, right in zip(offsets, offsets[1:]))
        ):
            raise ValueError("tick offsets must start at zero and strictly increase")
        if any(len(values) != len(offsets) for values in (tick.q, tick.v, tick.a)):
            raise ValueError("tick states must match its phase boundaries")
        knots, quantized = [], []
        previous_offset = None
        for index, (offset, q, v, a) in enumerate(zip(offsets, tick.q, tick.v, tick.a)):
            point = TrajectoryKnot(
                start_ns + round(offset * NANOSECONDS), JointState(q, v, a)
            )
            if knots and point.time_ns == knots[-1].time_ns:
                if not point.state.matches(
                    knots[-1].state
                ) and not _subnanosecond_match(
                    knots[-1].state, point.state, offset - previous_offset, limits
                ):
                    raise ValueError(
                        "distinct phase states cannot share a ROS nanosecond"
                    )
                quantized.append(point.time_ns)
                # Floating point phase sums can differ below ROS resolution.
                # Keep exact tick endpoints, otherwise the nearest phase state.
                if index == len(offsets) - 1 or (
                    point.time_ns != start_ns
                    and abs(offset * NANOSECONDS - round(offset * NANOSECONDS))
                    < abs(
                        previous_offset * NANOSECONDS
                        - round(previous_offset * NANOSECONDS)
                    )
                ):
                    knots[-1], previous_offset = point, offset
            else:
                knots.append(point)
                previous_offset = offset
        return cls(knots, quantized_times_ns=quantized)

    @classmethod
    def concatenate(cls, windows) -> TrajectoryWindow:
        """Join adjacent ticks without dropping their internal phase boundaries."""
        windows = tuple(windows)
        if not windows:
            raise ValueError("no trajectory windows")
        knots = list(windows[0].knots)
        for window in windows[1:]:
            if knots[-1].time_ns != window.start_ns:
                raise ValueError("trajectory windows must share a boundary time")
            if not knots[-1].state.matches(window.knots[0].state):
                raise ValueError("trajectory join is discontinuous")
            knots.extend(window.knots[1:])
        return cls(
            knots,
            quantized_times_ns=(
                t for window in windows for t in window.quantized_times_ns
            ),
        )

    def to_ros_message(self, joint_names, clock: RosTimeMapping):
        """Serialize exact nanosecond times without requiring ROS at import time."""
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        names = tuple(joint_names)
        if (
            len(names) != self.dof
            or len(set(names)) != self.dof
            or not all(isinstance(name, str) and name for name in names)
        ):
            raise ValueError("joint names must uniquely match trajectory dimensions")
        stamp_ns = clock.to_ros_ns(self.start_ns)
        if not 0 < stamp_ns < (2**31) * NANOSECONDS:
            raise ValueError("explicit trajectory stamp outside ROS time range")
        message = JointTrajectory()
        message.joint_names = list(names)
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(
            stamp_ns, NANOSECONDS
        )
        for knot in self.knots:
            duration = knot.time_ns - self.start_ns
            if duration >= (2**31) * NANOSECONDS:
                raise ValueError("trajectory duration outside ROS time range")
            point = JointTrajectoryPoint()
            point.positions = list(knot.state.position)
            point.velocities = list(knot.state.velocity)
            point.accelerations = list(knot.state.acceleration)
            point.time_from_start.sec, point.time_from_start.nanosec = divmod(
                duration, NANOSECONDS
            )
            message.points.append(point)
        return message


@dataclass(frozen=True)
class RosTimeMapping:
    """An explicit clock anchor for a single uninterrupted execution epoch."""

    monotonic_ns: int
    ros_ns: int

    def __post_init__(self):
        for name in ("monotonic_ns", "ros_ns"):
            object.__setattr__(self, name, _nanoseconds(getattr(self, name), name))

    def to_ros_ns(self, monotonic_ns: int) -> int:
        """Translate using the anchor, preserving integer nanosecond offsets."""
        return (
            self.ros_ns + _nanoseconds(monotonic_ns, "monotonic_ns") - self.monotonic_ns
        )

    def check_anchor(self, monotonic_ns: int, ros_ns: int, *, max_skew_ns: int) -> None:
        """Reject clock jumps instead of silently retiming an active trajectory."""
        ros_ns = _nanoseconds(ros_ns, "ros_ns")
        max_skew_ns = _nanoseconds(max_skew_ns, "max_skew_ns")
        if abs(self.to_ros_ns(monotonic_ns) - ros_ns) > max_skew_ns:
            raise ValueError("ROS clock changed during trajectory execution")
