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

"""Admit standard controller commands only after feedback alignment.

This is a command interlock, not a controller or a certified emergency stop.
The vendor SDK remains responsible for the physical transport.
"""

import json
import math
import signal
import threading
import time
from collections import deque

JOINTS = (*(f"joint{i}" for i in range(1, 8)), "gripper")
CONTROLLERS = ("arm_controller", "gripper_controller")


def position_only_arm_controller(controllers):
    """Check live claimed interfaces, rather than trusting a launch-file default."""
    arm = [item for item in controllers if item.name == "arm_controller"]
    return (
        len(arm) == 1
        and arm[0].state == "active"
        and set(arm[0].claimed_interfaces)
        == {f"{name}/position" for name in JOINTS[:7]}
    )


class CommandGate:
    """Small, clock-injected state machine shared by the ROS node and tests."""

    def __init__(
        self,
        limits,
        *,
        max_age=0.5,
        tolerance=0.001,
        feedback_margin_rad=0.02,
        gripper_feedback_margin_m=0.001,
        clock=time.monotonic,
    ):
        if (
            not math.isfinite(max_age)
            or max_age <= 0
            or not math.isfinite(tolerance)
            or tolerance <= 0
        ):
            raise ValueError("Feedback age and alignment tolerance must be positive")
        self.limits = dict(limits)
        # Physical/URDF stroke (0.1 m); opening commands stay 0.076 (ros_motion, VLA check below).
        self.limits["gripper"] = {"lower": 0.0, "upper": 0.1}
        if any(name not in self.limits for name in JOINTS):
            raise ValueError("Joint limits are required for every commanded joint")
        self.max_age, self.tolerance, self.clock = max_age, tolerance, clock
        self.feedback_margin_rad = feedback_margin_rad
        self.gripper_feedback_margin_m = gripper_feedback_margin_m
        if any(
            not math.isfinite(x) or x < 0
            for x in (feedback_margin_rad, gripper_feedback_margin_m)
        ):
            raise ValueError("Feedback margins must be finite and nonnegative")
        self.feedback = self.state = self.command = None
        self.feedback_time = self.state_time = self.command_time = float("-inf")
        self.stamp = float("-inf")
        self.enabled = False
        self.reason = "startup_closed"
        self.generation = 0
        self.last_forwarded_gripper = None
        self.last_forwarded = None
        self._vla_generation = None
        self._vla_config = None
        self.vla_goal_seen = False
        self.vla_entered_at = float("-inf")
        self.vla_clamp_tolerance_rad = 0.0
        self.gate_clamped = self.gate_clamp_rejected = 0
        self.gate_clamp_max_excess_rad = [0.0] * 7
        self.raw_command = None
        self.gripper_feedback_history = deque(maxlen=300)
        self.gripper_command_history = deque(maxlen=300)

    def reset_contact_history(self):
        self.last_forwarded_gripper = None
        self.gripper_feedback_history.clear()
        self.gripper_command_history.clear()

    def gripper_alignment(self):
        if (
            not self.fresh()
            or self.command is None
            or self.clock() - self.command_time > self.max_age
        ):
            return "misaligned"
        target, measured = self.command["gripper"], self.feedback["gripper"]
        if abs(target - measured) <= self.tolerance:
            return "aligned"
        if (
            self.last_forwarded_gripper is None
            or abs(target - self.last_forwarded_gripper) > self.tolerance
            or target > measured + self.tolerance
        ):
            return "misaligned"
        now = self.clock()
        for history in (self.gripper_feedback_history, self.gripper_command_history):
            window = [(t, value) for t, value in history if t >= now - 0.4]
            if (
                not window
                or window[0][0] > now - 0.3
                or now - window[-1][0] > self.max_age
            ):
                return "misaligned"
            values = [value for _, value in window]
            if max(values) - min(values) > 0.0005:
                return "misaligned"
        return "contact_hold"

    def values(self, names, positions, *, feedback=False):
        if len(names) != len(positions) or len(set(names)) != len(names):
            return None
        values = dict(zip(names, positions))
        for name in JOINTS:
            margin = (
                (
                    self.gripper_feedback_margin_m
                    if name == "gripper"
                    else self.feedback_margin_rad
                )
                if feedback
                else 0.0
            )
            if (
                name not in values
                or not math.isfinite(values[name])
                or not self.limits[name]["lower"] - margin
                <= values[name]
                <= self.limits[name]["upper"] + margin
            ):
                return None
        return {name: values[name] for name in JOINTS}

    def command_values(self, names, positions):
        """Command check: inside the limits, or not farther outside than the arm is.

        After a power cycle the arm can rest a few hundredths of a degree past a
        whole-degree firmware limit (j4 at 126.05 deg). The controller then holds that
        position and every command was rejected, so the gate could never re-arm.
        A command outside a limit is accepted only while the arm itself is at or past
        that limit, and only up to the current fresh feedback plus the alignment
        tolerance (encoder dither): holding or moving back in (DIVERGENCES #418).
        """
        values = self.values(names, positions)
        if values is not None or not self.fresh():
            return values
        if len(names) != len(positions) or len(set(names)) != len(names):
            return None
        raw = dict(zip(names, positions))
        result = {}
        for name in JOINTS:
            value = raw.get(name)
            if value is None or not math.isfinite(value):
                return None
            lower, upper = self.limits[name]["lower"], self.limits[name]["upper"]
            measured = self.feedback[name]
            if lower <= value <= upper:
                result[name] = value
            # alignment tolerance absorbs encoder dither between command and feedback
            elif (
                value > upper
                and measured >= upper - self.tolerance
                and value <= max(measured, upper) + self.tolerance
            ):
                result[name] = value
            elif (
                value < lower
                and measured <= lower + self.tolerance
                and value >= min(measured, lower) - self.tolerance
            ):
                result[name] = value
            else:
                return None
        return result

    def close(self, reason, *, force=False):
        self.end_vla()
        self.last_forwarded = None
        if not force and not self.enabled and self.reason == reason:
            return
        self.enabled = False
        self.reason = reason
        self.generation += 1

    def receive_feedback(self, names, positions, stamp, ros_now):
        values = self.values(names, positions, feedback=True)
        if (
            values is None
            or not math.isfinite(stamp)
            or not 0 <= ros_now - stamp <= self.max_age
        ):
            self.close("invalid_or_stale_feedback")
            self.feedback_time = float("-inf")
            return
        # The vendor can republish its cached message. Receipt time is not evidence.
        if stamp <= self.stamp:
            if stamp < self.stamp:
                self.close("feedback_clock_regressed")
                self.feedback_time = float("-inf")
            return
        self.stamp, self.feedback, self.feedback_time = stamp, values, self.clock()
        self.gripper_feedback_history.append((self.feedback_time, values["gripper"]))

    def receive_state(self, names, positions):
        self.state = self.values(names, positions, feedback=True)
        self.state_time = self.clock()

    def receive_command(self, names, positions):
        self.raw_command = None
        previous_rejected = self.gate_clamp_rejected
        excess = [0.0] * 7
        if self.vla_mode:
            self.command, excess = self._vla_values(names, positions)
        else:
            self.command = self.command_values(names, positions)
        self.command_time = self.clock()
        if self.command is None:
            self.close(
                "vla_clamp_excess"
                if self.gate_clamp_rejected > previous_rejected
                or (not self.enabled and self.reason == "vla_clamp_excess")
                else "invalid_controller_command"
            )
        else:
            self.gripper_command_history.append((
                self.command_time,
                self.command["gripper"],
            ))
        if self.command is not None and self.enabled and self.fresh():
            self.last_forwarded = self.command.copy()
            self.last_forwarded_gripper = self.command["gripper"]
            if any(excess):
                self.gate_clamped += 1
                self.gate_clamp_max_excess_rad = [
                    max(old, new)
                    for old, new in zip(self.gate_clamp_max_excess_rad, excess)
                ]
            return self.command
        return None

    @property
    def vla_mode(self):
        return self.enabled and self._vla_generation == self.generation

    def begin_vla(self, velocity_caps, *, tick_s=0.01):
        """Scope interpolation-error saturation to one enabled gate generation."""
        caps = tuple(float(v) for v in velocity_caps)
        if (
            len(caps) != 7
            or not all(math.isfinite(v) and v > 0 for v in caps)
            or not math.isfinite(tick_s)
            or tick_s <= 0
        ):
            raise ValueError("VLA requires seven finite positive velocity caps")
        if not self.enabled or not self.fresh():
            return False
        if self.vla_mode:
            return self._vla_config == (caps, tick_s)
        self.vla_clamp_tolerance_rad = max(0.005, 0.5 * max(caps) * tick_s)
        self._vla_generation = self.generation
        self._vla_config = (caps, tick_s)
        self.vla_goal_seen = False
        self.vla_entered_at = self.clock()
        self.gate_clamped = self.gate_clamp_rejected = 0
        self.gate_clamp_max_excess_rad = [0.0] * 7
        return True

    def end_vla(self):
        self._vla_generation = None
        self._vla_config = None
        self.vla_goal_seen = False

    def observe_vla_goals(self, active):
        """Keep mode through preemption, end it once no arm goal remains active."""
        if not self.vla_mode:
            return
        if active:
            self.vla_goal_seen = True
        elif self.vla_goal_seen:
            self.end_vla()

    def _vla_values(self, names, positions):
        empty = (None, [0.0] * 7)
        if len(names) != len(positions) or len(set(names)) != len(names):
            return empty
        raw = dict(zip(names, positions))
        if not all(name in raw and math.isfinite(raw[name]) for name in JOINTS):
            return empty
        if not 0 <= raw["gripper"] <= 0.076:
            return empty
        self.raw_command = {name: raw[name] for name in JOINTS}
        anchor = self.last_forwarded or self.feedback
        if anchor is None:
            return empty
        result = {name: raw[name] for name in JOINTS}
        excess = []
        for name in JOINTS[:7]:
            lower = min(self.limits[name]["lower"], anchor[name])
            upper = max(self.limits[name]["upper"], anchor[name])
            clipped = min(max(raw[name], lower), upper)
            excess.append(abs(raw[name] - clipped))
            result[name] = clipped
        if max(excess) > self.vla_clamp_tolerance_rad:
            self.gate_clamp_rejected += 1
            return empty
        return result, excess

    def fresh(self):
        return (
            self.feedback is not None
            and self.clock() - self.feedback_time <= self.max_age
        )

    def aligned(self, values, received, *, force_limited_close=False):
        return (
            self.fresh()
            and values is not None
            and self.clock() - received <= self.max_age
            and all(
                abs(values[name] - self.feedback[name]) <= self.tolerance
                or (
                    force_limited_close
                    and name == "gripper"
                    and self.gripper_alignment() == "contact_hold"
                )
                for name in JOINTS
            )
        )

    def can_activate(self):
        return self.aligned(self.state, self.state_time)

    def can_arm(self):
        return self.can_activate() and self.aligned(
            self.command, self.command_time, force_limited_close=True
        )

    def arm(self):
        if not self.can_arm():
            return False
        self.enabled, self.reason = True, "enabled"
        return True

    def tick(self):
        if (
            self.vla_mode
            and not self.vla_goal_seen
            and self.clock() - self.vla_entered_at > 1.0
        ):
            self.end_vla()
        if self.enabled and (
            not self.fresh() or self.clock() - self.command_time > self.max_age
        ):
            self.close("feedback_or_command_timeout")


def main():
    """Run the standard ROS service/action adapter without opening hardware."""
    import rclpy
    from action_msgs.msg import GoalStatus, GoalStatusArray
    from action_msgs.srv import CancelGoal
    from controller_manager_msgs.srv import ListControllers, SwitchController
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import SetBool

    class GateNode(Node):
        def __init__(self):
            super().__init__("nero_command_gate")
            self.shutting_down = False
            self.gate = CommandGate(
                json.loads(self.declare_parameter("joint_limits_json", "{}").value),
                max_age=self.declare_parameter("feedback_max_age_s", 0.5).value,
                tolerance=self.declare_parameter("alignment_tolerance", 0.001).value,
                feedback_margin_rad=self.declare_parameter(
                    "feedback_margin_rad", 0.02
                ).value,
                gripper_feedback_margin_m=self.declare_parameter(
                    "gripper_feedback_margin_m", 0.001
                ).value,
            )
            self.vendor_required = self.declare_parameter("vendor_required", True).value
            self.limits_source = self.declare_parameter(
                "joint_limits_source", "urdf"
            ).value
            self.vendor_closed = not self.vendor_required
            self.evidence_time = float("-inf")
            self.joint_rx_time = self.gripper_rx_time = float("-inf")
            self.motor_time = float("-inf")
            self.stream_id = None
            self.firmware_motion_limits = None
            self.controllers_active = False
            self.arm_position_only = False
            self.controllers_time = float("-inf")
            self.pending = None
            self._opening = None
            self._opening_since = 0.0
            self._opening_generation = None
            self._closed_generation = -1
            self._closing = None
            self._close_since = float("-inf")
            self._cancel_pending = []
            self.publisher = self.create_publisher(
                JointState, "/control/joint_states", 10
            )
            self.status = self.create_publisher(String, "/nero/command_gate/state", 1)
            self.create_subscription(
                JointState, "/feedback/joint_states", self.feedback, 10
            )
            self.create_subscription(JointState, "/joint_states", self.state, 10)
            self.create_subscription(
                JointState, "/nero/controller_commands", self.command, 10
            )
            self.create_subscription(
                String, "/trajectory_execution_event", self.stop, 10
            )
            self.vendor = self.create_client(SetBool, "/control_enable")
            self.create_subscription(
                String, "/nero/feedback_evidence", self.evidence, 1
            )
            self.create_subscription(
                DiagnosticArray, "/feedback/motor_status", self.motor_status, 10
            )
            self.list = self.create_client(
                ListControllers, "/controller_manager/list_controllers"
            )
            self.switch = self.create_client(
                SwitchController, "/controller_manager/switch_controller"
            )
            self.cancel = [
                self.create_client(
                    CancelGoal, f"/{name}/follow_joint_trajectory/_action/cancel_goal"
                )
                for name in CONTROLLERS
            ]
            self.create_service(SetBool, "/nero/command_gate/arm", self.arm)
            self.create_service(SetBool, "/nero/command_gate/vla", self.vla)
            self.create_subscription(
                GoalStatusArray,
                "/arm_controller/follow_joint_trajectory/_action/status",
                self.arm_goal_status,
                10,
            )
            self.timer = self.create_timer(0.05, self.tick)

        def feedback(self, message):
            self.gate.receive_feedback(
                message.name,
                message.position,
                message.header.stamp.sec + message.header.stamp.nanosec * 1e-9,
                self.get_clock().now().nanoseconds * 1e-9,
            )
            self.close_if_needed()

        def state(self, message):
            self.gate.receive_state(message.name, message.position)

        def evidence(self, message):
            from nero_loom.vendor_feedback import SDK_REVISION

            try:
                value = json.loads(message.data)
                now = time.monotonic()
                if (
                    isinstance(value["stream_id"], str)
                    and value["stream_id"]
                    and value["sdk_revision"] == SDK_REVISION
                    and value["all_groups_fresh"] is True
                    and all(
                        0 <= now - float(value[key]) <= 0.25
                        for key in ("host_monotonic_s", "joint_t_rx", "gripper_t_rx")
                    )
                ):
                    if (
                        self.stream_id is not None
                        and value["stream_id"] != self.stream_id
                    ):
                        self.gate.close("vendor_receive_stream_changed", force=True)
                        self.gate.reset_contact_history()
                        self.close_if_needed()
                    self.stream_id = value["stream_id"]
                    self.firmware_motion_limits = value.get("firmware_motion_limits")
                    self.evidence_time = float(value["host_monotonic_s"])
                    self.joint_rx_time = float(value["joint_t_rx"])
                    self.gripper_rx_time = float(value["gripper_t_rx"])
                    return
            except (ValueError, TypeError, KeyError):
                pass
            self.evidence_time = float("-inf")
            self.firmware_motion_limits = None

        def vla(self, request, response):
            if not request.data:
                self.gate.end_vla()
                response.success, response.message = True, "vla_mode_ended"
                return response
            try:
                from nero_loom.vendor_feedback import vla_velocity_caps

                if (
                    self.limits_source != "firmware_file"
                    or not self.arm_position_only
                    or not self.groups_fresh()
                    or not self.motors_enabled()
                    or not self.controllers_active
                    or time.monotonic() - self.controllers_time > self.gate.max_age
                ):
                    raise ValueError("feedback and active controllers are required")
                caps = vla_velocity_caps(self.firmware_motion_limits, self.gate.limits)
                already_active = self.gate.vla_mode
                response.success = self.gate.begin_vla(caps)
                response.message = (
                    (
                        "vla_mode_already_active"
                        if already_active
                        else "vla_mode_entered"
                    )
                    if response.success
                    else "vla_mode_not_entered"
                )
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                response.success, response.message = False, str(error)
            return response

        def arm_goal_status(self, message):
            if not self.gate.vla_mode:
                return
            active = any(
                status.status
                in (
                    GoalStatus.STATUS_ACCEPTED,
                    GoalStatus.STATUS_EXECUTING,
                    GoalStatus.STATUS_CANCELING,
                )
                for status in message.status_list
            )
            self.gate.observe_vla_goals(active)

        def groups_fresh(self):
            return not self.vendor_required or all(
                0 <= time.monotonic() - t <= 0.25
                for t in (self.evidence_time, self.joint_rx_time, self.gripper_rx_time)
            )

        def motor_status(self, message):
            states = {status.name: status for status in message.status}
            enabled = all(
                name in states
                and states[name].level == DiagnosticStatus.OK
                and {item.key: item.value for item in states[name].values}.get(
                    "enabled"
                )
                == "true"
                for name in JOINTS[:7]
            )
            stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
            age = self.get_clock().now().nanoseconds * 1e-9 - stamp
            self.motor_time = (
                time.monotonic() - age if enabled and 0 <= age <= 2.0 else float("-inf")
            )
            if not self.motors_enabled():
                self.gate.reset_contact_history()
            if self.gate.enabled and not self.motors_enabled():
                self.gate.close("motor_disabled_or_feedback_unavailable")
                self.close_if_needed()

        def motors_enabled(self):
            return (
                not self.vendor_required
                or 0 <= time.monotonic() - self.motor_time <= 2.0
            )

        def command(self, message):
            if self.gate.vla_mode and not self.arm_position_only:
                self.gate.close("vla_controller_interface_changed")
            if self.gate.enabled and not self.groups_fresh():
                self.gate.close("per_group_feedback_missing_or_stale")
            if self.gate.enabled and not self.motors_enabled():
                self.gate.close("motor_disabled_or_feedback_unavailable")
            if self.gate.enabled and (
                not self.controllers_active
                or time.monotonic() - self.controllers_time > self.gate.max_age
            ):
                self.gate.close("controllers_inactive")
            values = self.gate.receive_command(message.name, message.position)
            if values is not None:
                output = JointState()
                output.header.stamp = self.get_clock().now().to_msg()
                output.name, output.position = list(values), list(values.values())
                self.publisher.publish(output)
            self.close_if_needed()

        def stop(self, message):
            if message.data == "stop":
                self.gate.close("stop_requested", force=True)
                self.close_if_needed()

        def cancel_goals(self):
            if self.shutting_down:
                return
            self._cancel_pending = [
                client.call_async(CancelGoal.Request())
                for client in self.cancel
                if client.service_is_ready()
            ]

        def close_if_needed(self):
            if self.shutting_down or self.gate.enabled:
                return
            if (
                self._opening is not None
                and self._opening_generation == self.gate.generation
            ):
                return
            if self.vendor_required:
                if self._closed_generation != self.gate.generation:
                    self.vendor_closed = False
                    self._closed_generation = self.gate.generation
                    self.cancel_goals()
                if (
                    not self.vendor_closed
                    and self.vendor.service_is_ready()
                    and time.monotonic() - self._close_since >= 0.5
                    and (self._closing is None or self._closing.done())
                ):
                    request = SetBool.Request(data=False)
                    self._close_since = time.monotonic()
                    self._closing = self.vendor.call_async(request)
                    self._closing.add_done_callback(self.closed)
            elif self._closed_generation != self.gate.generation:
                self._closed_generation = self.gate.generation
                self.cancel_goals()

        def closed(self, future):
            if self.shutting_down:
                return
            if future is not self._closing:
                return
            try:
                self.vendor_closed = future.result().success
            except Exception:
                self.vendor_closed = False
            if self.vendor_closed:
                self.cancel_goals()

        def arm(self, request, response):
            if not request.data:
                self.gate.close("operator_closed", force=True)
                self.close_if_needed()
                response.success = True
            elif self.vendor_required:
                # Opening is completed asynchronously; clients inspect the state topic.
                if (
                    self.vendor_closed
                    and self.controllers_active
                    and time.monotonic() - self.controllers_time <= self.gate.max_age
                    and self.gate.can_arm()
                    and self.groups_fresh()
                    and self.motors_enabled()
                    and self._opening is None
                    and self.vendor.service_is_ready()
                ):
                    generation = self.gate.generation
                    self.vendor_closed = False
                    self._opening_since = time.monotonic()
                    self._opening_generation = generation
                    self._opening = self.vendor.call_async(SetBool.Request(data=True))
                    self._opening.add_done_callback(
                        lambda f: self.opened(f, generation)
                    )
                    response.success = True
            else:
                response.success = self.controllers_active and self.gate.arm()
            response.message = self.gate.reason
            return response

        def opened(self, future, generation):
            if self.shutting_down:
                return
            self._opening = None
            try:
                success = future.result().success
            except Exception:
                success = False
            if (
                success
                and generation == self.gate.generation
                and self.controllers_active
                and time.monotonic() - self.controllers_time <= self.gate.max_age
                and self.groups_fresh()
                and self.motors_enabled()
                and self.gate.arm()
            ):
                self.vendor_closed = False
            else:
                # A late enable response may follow a completed close request.
                # Require another close issued after that response.
                self._closing = None
                self._close_since = float("-inf")
                self.gate.close("vendor_open_failed_or_alignment_lost")
                self.close_if_needed()

        def listed(self, future):
            if self.shutting_down:
                return
            self.pending = None
            try:
                controllers = future.result().controller
                states = {item.name: item.state for item in controllers}
                self.arm_position_only = position_only_arm_controller(controllers)
                if self.gate.vla_mode and not self.arm_position_only:
                    self.gate.close("vla_controller_interface_changed")
                    self.close_if_needed()
                self.controllers_active = all(
                    states.get(name) == "active" for name in CONTROLLERS
                )
                self.controllers_time = time.monotonic()
                inactive = [
                    name for name in CONTROLLERS if states.get(name) == "inactive"
                ]
                if (
                    not self.controllers_active
                    and len(inactive)
                    + sum(states.get(name) == "active" for name in CONTROLLERS)
                    == 2
                    and self.vendor_closed
                    and self.gate.can_activate()
                    and self.groups_fresh()
                ):
                    request = SwitchController.Request()
                    request.activate_controllers, request.strictness = inactive, 2
                    request.activate_asap, request.timeout.sec = True, 3
                    self.pending = self.switch.call_async(request)
                    self.pending.add_done_callback(
                        lambda _: setattr(self, "pending", None)
                    )
            except Exception:
                self.controllers_active = False
                self.arm_position_only = False

        def tick(self):
            self.gate.tick()
            if self.gate.enabled and not self.groups_fresh():
                self.gate.close("per_group_feedback_missing_or_stale")
            if self.gate.enabled and not self.motors_enabled():
                self.gate.close("motor_disabled_or_feedback_unavailable")
            if (
                self._opening is not None
                and time.monotonic() - self._opening_since > 1.0
                and self.gate.reason != "vendor_open_timeout"
            ):
                self.gate.close("vendor_open_timeout")
            self.close_if_needed()
            if self.gate.enabled and (
                not self.controllers_active
                or time.monotonic() - self.controllers_time > self.gate.max_age
            ):
                self.gate.close("controllers_inactive")
                self.close_if_needed()
            if self.gate.enabled and any(
                item.node_name != self.get_name()
                or item.node_namespace != self.get_namespace()
                for item in self.get_publishers_info_by_topic("/control/joint_states")
            ):
                self.gate.close("conflicting_hardware_command_publisher")
                self.close_if_needed()
            if self.pending is None and self.list.service_is_ready():
                self.pending = self.list.call_async(ListControllers.Request())
                self.pending.add_done_callback(self.listed)
            self.status.publish(
                String(
                    data=json.dumps({
                        "enabled": self.gate.enabled,
                        "reason": self.gate.reason,
                        "can_arm": self.groups_fresh()
                        and self.motors_enabled()
                        and self.controllers_active
                        and time.monotonic() - self.controllers_time
                        <= self.gate.max_age
                        and self.vendor_closed
                        and self._opening is None
                        and self.gate.can_arm(),
                        "controllers_active": self.controllers_active,
                        "arm_position_command_only": self.arm_position_only,
                        "controllers_sample_monotonic_s": self.controllers_time,
                        "vendor_closed": self.vendor_closed,
                        "vendor_open_pending": self._opening is not None,
                        "generation": self.gate.generation,
                        "joint_limits_source": self.limits_source,
                        "vla_mode": self.gate.vla_mode,
                        "vla_clamp_tolerance_rad": self.gate.vla_clamp_tolerance_rad,
                        "gate_clamped": self.gate.gate_clamped,
                        "gate_clamp_max_excess_rad": self.gate.gate_clamp_max_excess_rad,
                        "gate_clamp_rejected": self.gate.gate_clamp_rejected,
                        "gripper_alignment": self.gate.gripper_alignment(),
                        "per_group_feedback_verified": self.vendor_required
                        and self.groups_fresh(),
                        "motors_enabled": self.motors_enabled(),
                    })
                )
            )

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = GateNode()
    shutdown_requested = threading.Event()
    previous_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(
            signum, lambda signum, frame: shutdown_requested.set()
        )
    try:
        # Raising KeyboardInterrupt inside a DDS take can become a pybind error.
        while rclpy.ok() and not shutdown_requested.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutting_down = True
        node.timer.cancel()
        node.gate.close("gate_shutdown", force=True)
        deadline = time.monotonic() + 3.0
        # The controller manager is shutting down concurrently. Only close the
        # vendor service here; do not cancel/switch controllers being destroyed.
        if node.vendor_required and node.vendor.service_is_ready():
            pending = node.vendor.call_async(SetBool.Request(data=False))
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.05)
                if pending.done() and node._opening is None:
                    break
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
