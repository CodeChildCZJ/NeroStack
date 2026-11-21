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

"""NERO motion through MoveIt services/actions and ros2_control controllers.

ROS imports stay optional so Windows clients and robot discovery do not need ROS.
No SDK or project-specific control loop is used by this backend.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))


#: Gate reasons an orderly stop leaves behind (run end, request_stop, reconcile
#: start, fresh gate node); reconcile_control re-arms after any of them.
GATE_ORDERLY_CLOSE_REASONS = frozenset(
    {"operator_closed", "stop_requested", "startup_closed"}
)
IK_MARGIN_ENOUGH_RAD = 0.25  # multi-seed IK: margins at or above this rank equal


def joint_limit_margin(q, limits):
    """Smallest distance (rad) of any arm joint in ``q`` to its limit."""
    margins = [
        min(q[j] - limits[j]["lower"], limits[j]["upper"] - q[j])
        for j in ARM_JOINTS
        if j in q and j in limits
    ]
    return min(margins) if margins else float("inf")


@dataclass(frozen=True)
class RosMotionConfig:
    """Machine-independent ROS names and explicit device dimensions."""

    joint_states_topic: str = "/joint_states"
    expected_hardware_mode: str = "mock"
    base_frame: str = "nero_base"
    tcp_link: str = "tcp_link"
    gripper_width_m: float = 0.076  # D6 VLA scale: normalized 1.0 <-> 0.076 m (training data)
    gripper_open_m: float = 0.095  # Agent "open" target + grasp width: measured stop 0.0961 m (11-16) minus 1 mm
    state_max_age_s: float = 0.5
    timeout_s: float = 30.0
    velocity_scaling: float = 0.1
    ik_seeds: int = 1  # >1: multi-seed IK keeping the max joint-limit margin (#413)
    ik_timeout_s: float = 2.0  # GetPositionIK budget of the current-seed solve (#423)
    ik_seed_timeout_s: float = 2.0  # budget of each perturbed-seed solve (#423)
    scene_wait_s: float = 3.0  # pre-motion wait for a post-motion acknowledged scene (#415)
    acceleration_scaling: float = 0.1
    cartesian_step_m: float = 0.005
    max_cartesian_joint_step_rad: float = 0.35
    goal_tolerance_rad: float = 0.02
    gripper_goal_tolerance_m: float = 0.002
    gripper_settle_s: float = 1.5  # gripper_target_reached polls feedback this long (#419)
    required_scene_cameras: tuple[str, ...] = ()
    scene_max_age_s: float = 1.0
    workspace_xyz_bounds: tuple[float, ...] | None = None
    vla_acceleration_rad_s2: float = 20.0
    vla_jerk_rad_s3: float = 800.0
    vla_start_delay_s: float = 0.5
    vla_use_length: int = 8
    vla_inference_mode: str = "synchronous"
    vla_latency_window: int = 5
    vla_timing_margin_s: float = 0.01
    vla_adaptive_lead: bool = False
    vla_lead_min_s: float = 0.05
    vla_lead_max_s: float = 0.30
    vla_adaptive_first_lead: bool = True
    vla_first_lead_min_s: float = 0.30
    stationary_window_s: float = 0.3
    stationary_extra_delay_s: float = 0.0

    def __post_init__(self):
        if type(self.vla_use_length) is not int or self.vla_use_length not in (8, 10):
            raise ValueError("vla_use_length must be 8 or 10")
        if self.vla_inference_mode not in {"always", "latency", "synchronous"}:
            raise ValueError("invalid VLA inference mode")
        if type(self.vla_latency_window) is not int or self.vla_latency_window not in (
            5,
            10,
        ):
            raise ValueError("vla_latency_window must be 5 or 10")
        if type(self.vla_adaptive_lead) is not bool:
            raise ValueError("vla_adaptive_lead must be boolean")
        if type(self.vla_adaptive_first_lead) is not bool:
            raise ValueError("vla_adaptive_first_lead must be boolean")
        if (
            not math.isfinite(self.stationary_extra_delay_s)
            or self.stationary_extra_delay_s < 0
        ):
            raise ValueError("stationary_extra_delay_s must be finite and nonnegative")
        if not (0 < self.vla_lead_min_s <= self.vla_lead_max_s):
            raise ValueError("VLA lead bounds must be positive and ordered")
        if self.expected_hardware_mode not in {"mock", "topics"}:
            raise ValueError("expected_hardware_mode must be mock or topics")
        if not set(self.required_scene_cameras) <= {"cam_high", "cam_wrist"}:
            raise ValueError("required_scene_cameras must contain NERO camera names")
        for name in (
            "gripper_width_m",
            "gripper_open_m",
            "state_max_age_s",
            "timeout_s",
            "cartesian_step_m",
            "max_cartesian_joint_step_rad",
            "goal_tolerance_rad",
            "gripper_goal_tolerance_m",
            "gripper_settle_s",
            "scene_max_age_s",
            "vla_acceleration_rad_s2",
            "vla_jerk_rad_s3",
            "vla_start_delay_s",
            "vla_timing_margin_s",
            "vla_lead_min_s",
            "vla_lead_max_s",
            "vla_first_lead_min_s",
            "stationary_window_s",
            "scene_wait_s",
            "ik_timeout_s",
            "ik_seed_timeout_s",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 1 <= int(self.ik_seeds) <= 32:
            raise ValueError("ik_seeds must be in [1, 32]")
        for name in ("velocity_scaling", "acceleration_scaling"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.workspace_xyz_bounds is not None:
            bounds = np.asarray(self.workspace_xyz_bounds, dtype=float)
            if (
                bounds.shape != (6,)
                or not np.isfinite(bounds).all()
                or np.any(bounds[:3] >= bounds[3:])
            ):
                raise ValueError(
                    "workspace_xyz_bounds must contain finite lower xyz and upper xyz"
                )


class RosMotionClient:
    """Synchronous tool calls backed by an independently spinning ROS executor."""

    def __init__(self, config: RosMotionConfig | None = None):
        import rclpy
        from action_msgs.msg import GoalStatusArray
        from control_msgs.action import FollowJointTrajectory
        from control_msgs.msg import JointTrajectoryControllerState
        from controller_manager_msgs.srv import SwitchController
        from moveit_msgs.action import ExecuteTrajectory, MoveGroup
        from moveit_msgs.srv import (
            ApplyPlanningScene,
            GetCartesianPath,
            GetPlanningScene,
            GetPositionFK,
            GetPositionIK,
            GetStateValidity,
        )
        from rclpy.action import ActionClient
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from std_srvs.srv import SetBool

        self.config = config or RosMotionConfig()
        self.context = Context()
        rclpy.init(context=self.context)
        self.node = Node(f"loom_nero_{time.monotonic_ns()}", context=self.context)
        self._condition = threading.Condition(threading.RLock())
        self._operation = threading.Lock()
        self._scene_lock = threading.Lock()
        self._joints: dict[str, float] = {}
        self._state_time = 0.0
        self._hardware_time = 0.0
        self._hardware_stamp = 0.0
        self._hardware_values = {}
        self._hardware_history = deque(maxlen=300)
        self._trajectory_feedback = {}
        self._gate = {}
        self._gate_time = 0.0
        self._scene_state = {}
        self._scene_time = 0.0
        self._scene_not_before = 0.0
        self._runtime: dict[str, Any] = {}
        self._feedback_evidence = {}
        self._active = {}
        self._pending = {}
        self._epoch = 0
        self._closed = False
        self._uncertain = False
        self._controller_goal_ids = {"arm": set(), "gripper": set()}
        self._stop_pub = self.node.create_publisher(
            String, "/trajectory_execution_event", 1
        )
        self.node.create_subscription(
            JointState, self.config.joint_states_topic, self._state, 10
        )
        self.node.create_subscription(
            JointState, "/feedback/joint_states", self._hardware_state, 10
        )
        self.node.create_subscription(
            String, "/nero/command_gate/state", self._gate_state, 1
        )
        self.node.create_subscription(
            String, "/nero/feedback_evidence", self._evidence_message, 1
        )
        self.node.create_subscription(
            String, "/nero/scene_clouds/state", self._scene_message, 1
        )
        for controller in ("arm", "gripper"):
            self.node.create_subscription(
                JointTrajectoryControllerState,
                f"/{controller}_controller/controller_state",
                lambda message, name=controller: self._trajectory_state(name, message),
                1,
            )
            self.node.create_subscription(
                GoalStatusArray,
                f"/{controller}_controller/follow_joint_trajectory/_action/status",
                lambda message, name=controller: self._controller_goals(name, message),
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
        self.node.create_subscription(
            String,
            "/nero/runtime",
            self._runtime_message,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._services = {
            "switch_controllers": self.node.create_client(
                SwitchController, "/controller_manager/switch_controller"
            ),
            "fk": self.node.create_client(GetPositionFK, "/compute_fk"),
            "ik": self.node.create_client(GetPositionIK, "/compute_ik"),
            "cartesian": self.node.create_client(
                GetCartesianPath, "/compute_cartesian_path"
            ),
            "validity": self.node.create_client(
                GetStateValidity, "/check_state_validity"
            ),
            "scene": self.node.create_client(
                ApplyPlanningScene, "/apply_planning_scene"
            ),
            "read_scene": self.node.create_client(
                GetPlanningScene, "/get_planning_scene"
            ),
        }
        self._gate_arm = self.node.create_client(SetBool, "/nero/command_gate/arm")
        self._gate_vla = self.node.create_client(SetBool, "/nero/command_gate/vla")
        self._actions = {
            "move": ActionClient(self.node, MoveGroup, "/move_action"),
            "execute": ActionClient(
                self.node, ExecuteTrajectory, "/execute_trajectory"
            ),
            "arm": ActionClient(
                self.node,
                FollowJointTrajectory,
                "/arm_controller/follow_joint_trajectory",
            ),
            "gripper": ActionClient(
                self.node,
                FollowJointTrajectory,
                "/gripper_controller/follow_joint_trajectory",
            ),
        }
        self._executor = SingleThreadedExecutor(context=self.context)
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def _controller_goals(self, name, message):
        with self._condition:
            self._controller_goal_ids[name] = {
                bytes(status.goal_info.goal_id.uuid)
                for status in message.status_list
                if status.status in (1, 2, 3)
            }

    def _trajectory_state(self, name, message):
        def positions(*fields):
            for field in fields:
                value = getattr(message, field, None)
                if value is not None and len(value.positions):
                    return list(value.positions)
            return []

        sample = {
            "received_monotonic_s": time.monotonic(),
            "stamp_ros_s": message.header.stamp.sec
            + message.header.stamp.nanosec * 1e-9,
            "joint_names": list(message.joint_names),
            "desired_position": positions("reference", "desired"),
            "actual_position": positions("feedback", "actual"),
            "position_error": positions("error"),
        }
        with self._condition:
            self._trajectory_feedback[name] = sample

    def _state(self, message):
        values = dict(zip(message.name, message.position))
        if not all(
            name in values and math.isfinite(values[name]) for name in ARM_JOINTS
        ):
            return
        with self._condition:
            self._joints = values
            self._state_time = time.monotonic()
            self._condition.notify_all()

    def _runtime_message(self, message):
        try:
            value = json.loads(message.data)
        except (ValueError, TypeError):
            return
        if not isinstance(value, dict):
            return
        with self._condition:
            self._runtime = value
            self._condition.notify_all()

    def _hardware_state(self, message):
        values = dict(zip(message.name, message.position))
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        ros_now = self.node.get_clock().now().nanoseconds * 1e-9
        if (
            all(
                name in values and math.isfinite(values[name])
                for name in (*ARM_JOINTS, "gripper")
            )
            and 0 <= ros_now - stamp <= self.config.state_max_age_s
            and stamp > self._hardware_stamp
        ):
            with self._condition:
                self._hardware_stamp = stamp
                self._hardware_time = time.monotonic()
                self._hardware_values = values
                self._hardware_history.append((self._hardware_time, dict(values)))
                self._condition.notify_all()

    def _gate_state(self, message):
        try:
            value = json.loads(message.data)
        except (ValueError, TypeError):
            return
        if isinstance(value, dict):
            with self._condition:
                self._gate = value
                self._gate_time = time.monotonic()

    def _gate_closed_message(self):
        """Gate-closed error naming the gate's reason and the step that can clear it.

        A motor fault cannot be cleared by reconcile_control (it never enables
        motors), so do not send the planner into reconcile retries (#424).
        """
        reason = str(self._gate.get("reason") or "unknown")
        if not self._gate.get("motors_enabled", True) or reason.startswith("motor"):
            return (
                f"hardware_command_gate_closed_or_stale:{reason}; "
                "next: operator_must_clear_motor_fault"
            )
        if reason in GATE_ORDERLY_CLOSE_REASONS:
            # The raw names read like an external stop request; Opus finished
            # "blocked" on "stop_requested" (11-18). It is the routine closure
            # that every stop, run end and reconcile start leaves behind (#428).
            reason = "closed_after_routine_stop_normal"
        return f"hardware_command_gate_closed_or_stale:{reason}; next: reconcile_control"

    def _evidence_message(self, message):
        try:
            value = json.loads(message.data)
            if isinstance(value, dict):
                self._feedback_evidence = value
        except (TypeError, ValueError):
            pass

    def runtime(self):
        with self._condition:
            return dict(self._runtime)

    def wait_stationary(self, not_before, *, delay_max_s, tolerance_rad):
        """Confirm arm and gripper raw feedback settles before new evidence."""
        if self.config.expected_hardware_mode == "mock":
            return time.monotonic()
        if (
            delay_max_s is None
            or tolerance_rad is None
            or not np.isfinite([delay_max_s, tolerance_rad]).all()
            or min(delay_max_s, tolerance_rad) < 0
        ):
            raise RuntimeError("observation_feedback_timing_not_measured")
        deadline = time.monotonic() + self.config.timeout_s
        while time.monotonic() < deadline:
            self.joints()
            now = time.monotonic()
            evidence = self._feedback_evidence
            with self._condition:
                received_samples = [
                    (t, q)
                    for t, q in self._hardware_history
                    if t
                    >= max(
                        not_before + delay_max_s + self.config.stationary_extra_delay_s,
                        now - self.config.stationary_window_s - 0.1 - delay_max_s,
                    )
                ]
            # Source receive times precede ROS callback times. Match an already
            # covered interval instead of chasing the newest unbracketed callback.
            proven_until = max(
                (item["t_last"] for item in evidence.get("q_history") or []),
                default=float("-inf"),
            )
            # The bracket below needs a proven reading delay_max_s after the last
            # sample, so only samples at least that old can ever qualify; using
            # samples up to proven_until itself never converges when delay > 0.
            samples = [
                (t, q)
                for t, q in received_samples
                if t <= proven_until - delay_max_s
            ]
            if (
                samples
                and samples[0][0] <= now - self.config.stationary_window_s
                and samples[-1][0] - samples[0][0] >= self.config.stationary_window_s
                and now - samples[-1][0] <= self.config.state_max_age_s
                and evidence.get("all_groups_fresh")
                and 0 <= now - evidence.get("host_monotonic_s", float("-inf")) <= 0.25
            ):
                from realstack.perception.rpent_upstream_views import (
                    qpos_bracket_from_history,
                )

                bracket, _, _ = qpos_bracket_from_history(
                    evidence.get("q_history"),
                    samples[0][0],
                    samples[-1][0],
                    arm_delay_max_s=delay_max_s,
                )
                widths = [q["gripper"] for _, q in received_samples]
                raw_arm = np.asarray(
                    [[q[name] for name in ARM_JOINTS] for _, q in received_samples]
                )
                if (
                    bracket is not None
                    and bracket.delta_linf_rad <= tolerance_rad
                    and np.max(np.ptp(raw_arm, axis=0)) <= tolerance_rad
                    and max(widths) - min(widths)
                    <= self.config.gripper_goal_tolerance_m
                ):
                    return now
            time.sleep(0.02)
        raise RuntimeError("post_motion_stationary_feedback_unavailable")

    def _scene_message(self, message):
        try:
            value = json.loads(message.data)
            if isinstance(value, dict):
                self._scene_state, self._scene_time = value, time.monotonic()
        except (TypeError, ValueError):
            pass

    def _scene_fresh(self):
        if not self.config.required_scene_cameras:
            return True
        now = time.monotonic()
        return now - self._scene_time <= self.config.scene_max_age_s and all(
            self._scene_state.get(camera, {}).get("ok") is True
            and 0
            <= now
            - self._scene_state[camera].get("captured_monotonic_s", float("-inf"))
            <= self.config.scene_max_age_s
            and self._scene_state[camera].get("captured_monotonic_s", 0)
            >= getattr(self, "_scene_not_before", 0)
            + (self._scene_state[camera].get("capture_uncertainty_s") or 0.0)
            for camera in self.config.required_scene_cameras
        )

    def _scene_stale_detail(self):
        """Which _scene_fresh condition failed (diagnostic only, #417)."""
        now = time.monotonic()
        parts = [f"state_age={now - self._scene_time:.2f}"]
        for camera in self.config.required_scene_cameras:
            item = self._scene_state.get(camera, {})
            captured = item.get("captured_monotonic_s")
            parts.append(
                f"{camera}:ok={item.get('ok')},reason={item.get('reason')},"
                + (
                    f"age={now - captured:.2f},"
                    f"after_not_before={captured - getattr(self, '_scene_not_before', 0):.2f},"
                    f"unc={item.get('capture_uncertainty_s')}"
                    if captured is not None
                    else "no_capture"
                )
            )
        return ";".join(parts)

    def joints(self, *, wait_s=0.0):
        deadline = time.monotonic() + wait_s
        with self._condition:
            while time.monotonic() < deadline:
                now = time.monotonic()
                if (
                    self._joints
                    and now - self._state_time <= self.config.state_max_age_s
                    and (
                        self._runtime.get("hardware_mode") != "topics"
                        or now - self._hardware_time <= self.config.state_max_age_s
                    )
                ):
                    break
                self._condition.wait(timeout=max(0.0, deadline - now))
            if (
                not self._joints
                or time.monotonic() - self._state_time > self.config.state_max_age_s
            ):
                raise RuntimeError("joint_state_missing_or_stale")
            if (
                self._runtime.get("hardware_mode") == "topics"
                and time.monotonic() - self._hardware_time > self.config.state_max_age_s
            ):
                raise RuntimeError("physical_joint_feedback_missing_or_stale")
            return dict(self._joints)

    def wait_ready(self, timeout_s=60.0):
        deadline = time.monotonic() + timeout_s
        self.joints(wait_s=timeout_s)
        with self._condition:
            while not self._runtime and time.monotonic() < deadline:
                self._condition.wait(timeout=max(0.0, deadline - time.monotonic()))
        if self.runtime().get("hardware_mode") != self.config.expected_hardware_mode:
            raise RuntimeError("nero_runtime_provenance_missing")
        for name in ("fk", "cartesian", "validity"):
            if not self._services[name].wait_for_service(
                timeout_sec=max(0.0, deadline - time.monotonic())
            ):
                raise TimeoutError(f"ROS service unavailable: {name}")

    @staticmethod
    def _wait(future, timeout_s):
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        if not event.wait(timeout_s) and not future.done():
            raise TimeoutError("ROS request timed out")
        error = future.exception()
        if error is not None:
            raise error
        return future.result()

    def _service(self, name, request):
        client = self._services[name]
        if not client.wait_for_service(timeout_sec=self.config.timeout_s):
            raise TimeoutError(f"ROS service unavailable: {name}")
        return self._wait(client.call_async(request), self.config.timeout_s)

    def _robot_state(self, joints=None):
        from moveit_msgs.msg import RobotState

        values = (
            self.joints(wait_s=self.config.state_max_age_s)
            if joints is None
            else joints
        )
        state = RobotState()
        state.joint_state.name = list(values)
        state.joint_state.position = [float(v) for v in values.values()]
        return state

    def fk(self, joints=None, *, link=None):
        from moveit_msgs.srv import GetPositionFK

        request = GetPositionFK.Request()
        request.header.frame_id = self.config.base_frame
        request.fk_link_names = [link or self.config.tcp_link]
        request.robot_state = self._robot_state(joints)
        response = self._service("fk", request)
        if response.error_code.val != 1 or len(response.pose_stamped) != 1:
            raise RuntimeError(f"MoveIt FK failed: {response.error_code.val}")
        return response.pose_stamped[0].pose

    def ik(self, pose, *, avoid_collisions=True):
        from moveit_msgs.srv import GetPositionIK

        def solve(seed, timeout_s):
            request = GetPositionIK.Request()
            request.ik_request.group_name = "arm"
            request.ik_request.ik_link_name = self.config.tcp_link
            request.ik_request.robot_state = self._robot_state(seed)
            request.ik_request.pose_stamped.header.frame_id = self.config.base_frame
            request.ik_request.pose_stamped.pose = pose
            request.ik_request.avoid_collisions = avoid_collisions
            # KDL keeps random-restarting until this budget ends when the pose is
            # unreachable; a reachable pose solves in milliseconds (#423). Humble's
            # move_group reads only whole seconds: a budget < 1 s means one default
            # solver attempt (5 ms KDL), which misses ~20% of reachable poses.
            request.ik_request.timeout.sec = int(timeout_s)
            request.ik_request.timeout.nanosec = int((timeout_s % 1.0) * 1e9)
            response = self._service("ik", request)
            if response.error_code.val != 1:
                return None, response.error_code.val
            return dict(
                zip(
                    response.solution.joint_state.name,
                    response.solution.joint_state.position,
                )
            ), 1

        current = self.joints(wait_s=self.config.state_max_age_s)
        best, code = solve(None, self.config.ik_timeout_s)
        seeds = int(getattr(self.config, "ik_seeds", 1) or 1)
        limits = (self.runtime().get("joint_limits") or {}) if seeds > 1 else {}
        if (
            seeds > 1
            and best is not None
            and joint_limit_margin(best, limits) >= IK_MARGIN_ENOUGH_RAD
        ):
            # Margins >= IK_MARGIN_ENOUGH_RAD rank equal and the nearest wins, so the
            # current-seed solution already is the pick (#423).
            seeds = 1
        if seeds > 1:
            # 7-DoF: the solution nearest the current seed can sit on a joint limit
            # (j6 1 deg off it on the real arm), which leaves no straight-line motion.
            # Try fixed perturbed seeds and keep the solution farthest from any limit,
            # nearest the current state on ties (DIVERGENCES #413).
            rng = np.random.default_rng(0)
            candidates = [] if best is None else [best]
            for _ in range(seeds - 1):
                seed = dict(current)
                for joint in ARM_JOINTS:
                    if joint in limits and joint in seed:
                        low, high = limits[joint]["lower"], limits[joint]["upper"]
                        seed[joint] = float(
                            np.clip(seed[joint] + rng.normal(0, 0.6), low, high)
                        )
                found, error = solve(seed, self.config.ik_seed_timeout_s)
                if found is None:
                    code = code if best is not None else error
                    continue
                candidates.append(found)
            if candidates:
                best = max(
                    candidates,
                    key=lambda q: (
                        # margins >= 0.25 rad count as equal, then nearest wins
                        round(
                            min(joint_limit_margin(q, limits), IK_MARGIN_ENOUGH_RAD), 3
                        ),
                        -sum((q[j] - current[j]) ** 2 for j in ARM_JOINTS if j in q),
                    ),
                )
        if best is None:
            raise RuntimeError(f"MoveIt IK failed: {code}")
        return best

    def state_valid(self, joints=None):
        from moveit_msgs.srv import GetStateValidity

        request = GetStateValidity.Request()
        request.robot_state = self._robot_state(joints)
        request.group_name = "arm"
        response = self._service("validity", request)
        return {
            "valid": response.valid,
            "contacts": [
                [c.contact_body_1, c.contact_body_2] for c in response.contacts
            ],
        }

    def apply_box(self, name, xyz, size, *, remove=False):
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject
        from moveit_msgs.srv import ApplyPlanningScene
        from shape_msgs.msg import SolidPrimitive

        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        obj = CollisionObject()
        obj.id = name
        obj.header.frame_id = self.config.base_frame
        obj.operation = CollisionObject.REMOVE if remove else CollisionObject.ADD
        if not remove:
            shape = SolidPrimitive(
                type=SolidPrimitive.BOX, dimensions=list(map(float, size))
            )
            pose = Pose()
            pose.orientation.w = 1.0
            pose.position.x, pose.position.y, pose.position.z = map(float, xyz)
            obj.primitives = [shape]
            obj.primitive_poses = [pose]
        request.scene.world.collision_objects = [obj]
        return self._service("scene", request).success

    def scene(self):
        """Read MoveIt's world objects, attachments and ACM.

        No caller reads the occupancy map; requesting OCTOMAP serializes the live
        octree in move_group, which segfaulted there under concurrent updates.
        """
        from moveit_msgs.msg import PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene

        request = GetPlanningScene.Request()
        request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
            | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
            | PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        )
        return self._service("read_scene", request).scene

    @contextmanager
    def object_contact(self, name, touch_links):
        """Temporarily allow only target/finger contact in the standard ACM.

        The deployment has one planning-scene writer. A concurrent ACM change
        prevents blind restoration and requires operator reconciliation.
        """
        from moveit_msgs.srv import ApplyPlanningScene

        from nero_runtime.scene import contact_matrix, matrix_signature

        if self._closed or self._uncertain:
            raise RuntimeError("motion_client_closed_or_outcome_unknown")
        if not self._scene_lock.acquire(blocking=False):
            raise RuntimeError("planning_scene_contact_in_progress")
        baseline = applied = None
        try:
            scene = self.scene()
            if not any(obj.id == name for obj in scene.world.collision_objects):
                raise ValueError("Contact target is absent from the planning scene")
            baseline = deepcopy(scene.allowed_collision_matrix)
            requested = contact_matrix(baseline, name, touch_links)
            request = ApplyPlanningScene.Request()
            request.scene.is_diff = True
            request.scene.allowed_collision_matrix = requested
            # Treat a lost response as an uncertain application, too.
            applied = requested
            if not self._service("scene", request).success:
                raise RuntimeError("MoveIt refused target contact matrix")
            actual = self.scene().allowed_collision_matrix
            if matrix_signature(actual) != matrix_signature(requested):
                raise RuntimeError("Target contact matrix readback mismatch")
            yield
        finally:
            try:
                if applied is not None:
                    current = self.scene().allowed_collision_matrix
                    if matrix_signature(current) not in {
                        matrix_signature(applied),
                        matrix_signature(baseline),
                    }:
                        raise RuntimeError(
                            "Concurrent ACM update; restore requires reconciliation"
                        )
                    request = ApplyPlanningScene.Request()
                    request.scene.is_diff = True
                    request.scene.allowed_collision_matrix = baseline
                    if not self._service("scene", request).success or matrix_signature(
                        self.scene().allowed_collision_matrix
                    ) != matrix_signature(baseline):
                        raise RuntimeError("Target contact matrix restoration failed")
            except BaseException:
                self._uncertain = True
                self._publish_stop()
                raise
            finally:
                self._scene_lock.release()

    def attach_object(self, name, *, touch_links):
        """Transfer a known world object to the TCP using MoveIt's scene API."""
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        from moveit_msgs.srv import ApplyPlanningScene

        if (
            not name
            or not touch_links
            or not all(isinstance(x, str) and x for x in touch_links)
        ):
            raise ValueError(
                "Attachment requires an object ID and explicit touch links"
            )
        if not any(obj.id == name for obj in self.scene().world.collision_objects):
            raise ValueError("Attachment object does not exist in the planning scene")
        from nero_runtime.scene import contact_matrix

        contact_matrix(self.scene().allowed_collision_matrix, name, touch_links)
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = request.scene.robot_state.is_diff = True
        attached = AttachedCollisionObject()
        attached.link_name = self.config.tcp_link
        attached.touch_links = list(touch_links)
        attached.object.id = name
        attached.object.operation = CollisionObject.ADD
        request.scene.robot_state.attached_collision_objects = [attached]
        return {"ok": self._service("scene", request).success, "object_id": name}

    def detach_object(self, name):
        """Return an attached object to the world at its current pose."""
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        from moveit_msgs.srv import ApplyPlanningScene

        if not any(
            obj.object.id == name
            for obj in self.scene().robot_state.attached_collision_objects
        ):
            raise ValueError("Object is not attached")
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = request.scene.robot_state.is_diff = True
        attached = AttachedCollisionObject()
        attached.link_name = self.config.tcp_link
        attached.object.id = name
        attached.object.operation = CollisionObject.REMOVE
        request.scene.robot_state.attached_collision_objects = [attached]
        return {"ok": self._service("scene", request).success, "object_id": name}

    @staticmethod
    def make_pose(position, quaternion_xyzw):
        from geometry_msgs.msg import Pose

        p, q = np.asarray(position, float), np.asarray(quaternion_xyzw, float)
        if (
            p.shape != (3,)
            or q.shape != (4,)
            or not np.isfinite(np.r_[p, q]).all()
            or np.linalg.norm(q) < 1e-9
        ):
            raise ValueError("Pose requires finite xyz and a nonzero quaternion")
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = p.tolist()
        (
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ) = (q / np.linalg.norm(q)).tolist()
        return pose

    def move_pose(self, position, quaternion_xyzw, *, linear=False):
        """Reuse collision-aware IK and OMPL to reach an absolute TCP pose."""
        epoch = self.epoch()
        target = self.make_pose(position, quaternion_xyzw)
        if linear:
            return self.cartesian_delta([0.0, 0.0, 0.0], target_pose=target)
        if self.config.workspace_xyz_bounds is not None:
            bounds = np.asarray(self.config.workspace_xyz_bounds)
            if np.any(np.asarray(position) < bounds[:3]) or np.any(
                np.asarray(position) > bounds[3:]
            ):
                return {"ok": False, "reason": "tcp_outside_workspace"}
        joints = self.ik(target)
        return self.move_joints(
            [joints[name] for name in ARM_JOINTS], expected_epoch=epoch
        )

    def _action(self, name, goal, epoch):
        client = self._actions[name]
        if not client.wait_for_server(timeout_sec=self.config.timeout_s):
            raise TimeoutError(f"ROS action unavailable: {name}")
        with self._condition:
            if epoch != self._epoch or self._closed:
                return {
                    "ok": False,
                    "state": "CANCELLED",
                    "reason": "stopped_before_goal_submission",
                }
            pending = client.send_goal_async(goal)
            self._pending[pending] = name
        try:
            handle = self._wait(pending, self.config.timeout_s)
        except Exception:
            self._uncertain = True
            # A late accepted goal must not escape cancellation after timeout.
            pending.add_done_callback(self._cancel_late_goal)
            raise
        if not handle.accepted:
            with self._condition:
                self._pending.pop(pending, None)
            return {"ok": False, "state": "FAILED", "reason": "goal_rejected"}
        try:
            result_future = handle.get_result_async()
        except Exception:
            self._uncertain = True
            pending.add_done_callback(self._cancel_late_goal)
            raise
        with self._condition:
            self._active[pending] = (handle, result_future, name)
            self._pending.pop(pending, None)
            cancelled = self._epoch != epoch
        if cancelled:
            self._publish_stop()
            handle.cancel_goal_async()
        try:
            deadline = time.monotonic() + self.config.timeout_s
            while not result_future.done():
                if time.monotonic() >= deadline:
                    raise TimeoutError("ROS action timed out")
                try:
                    self.joints()
                    if not self._scene_fresh():
                        raise RuntimeError(
                            "required_scene_cloud_unavailable_or_stale:"
                            + self._scene_stale_detail()
                        )
                except RuntimeError as error:
                    self._publish_stop()
                    self._wait(handle.cancel_goal_async(), 5.0)
                    stopped = self._wait(result_future, 5.0)
                    if stopped.status not in (4, 5, 6):
                        self._uncertain = True
                    return {
                        "ok": False,
                        "state": "FAILED",
                        "reason": str(error),
                        "outcome_unknown": self._uncertain,
                        "next": "reconnect" if self._uncertain else "reconcile_control",
                    }
                time.sleep(0.02)
            result = result_future.result()
            if result.status not in (4, 5, 6):
                raise RuntimeError("action_result_without_terminal_status")
        except TimeoutError:
            self._uncertain = True
            self._publish_stop()
            self._wait(handle.cancel_goal_async(), 5.0)
            raise
        except Exception:
            self._uncertain = True
            self._publish_stop()
            handle.cancel_goal_async()
            raise
        finally:
            terminal = False
            if result_future.done():
                try:
                    terminal = result_future.result().status in (4, 5, 6)
                except Exception:
                    self._uncertain = True
            with self._condition:
                if terminal:
                    self._active.pop(pending, None)
        error = result.result.error_code
        code = error.val if hasattr(error, "val") else int(error)
        success_code = 0 if name == "gripper" else 1
        success = result.status == 4 and code == success_code and self._epoch == epoch
        trajectory = (
            goal.trajectory
            if name == "gripper"
            else goal.trajectory.joint_trajectory
            if name == "execute"
            else None
        )
        if (
            success
            and name in {"execute", "gripper"}
            and self.config.expected_hardware_mode == "topics"
        ):
            trajectory = (
                goal.trajectory
                if name == "gripper"
                else goal.trajectory.joint_trajectory
            )
            success = self._measured_endpoint(trajectory)
            if not success:
                self._publish_stop()
        if name == "move" and success:
            from moveit_msgs.action import ExecuteTrajectory

            execution = ExecuteTrajectory.Goal()
            execution.trajectory = result.result.planned_trajectory
            return self._action("execute", execution, epoch)
        if name in {"execute", "gripper"}:
            self._scene_not_before = time.monotonic()
        return {
            "ok": success,
            "state": "COMPLETED"
            if success
            else "CANCELLED"
            if self._epoch != epoch
            else "FAILED",
            "error_code": code,
            "action_status": result.status,
            "measured_endpoint_verified": success
            if self.config.expected_hardware_mode == "topics"
            and trajectory is not None
            and "gripper" not in trajectory.joint_names
            else None,
            "gripper_target_reached": self._gripper_target_reached(trajectory)
            if self.config.expected_hardware_mode == "topics"
            and name in {"execute", "gripper"}
            else None,
            "gripper_command_completed": success if name == "gripper" else None,
            "gripper_holding": None,
            "hardware_mode": self.runtime().get("hardware_mode"),
        }

    def _gripper_target_reached(self, trajectory):
        if "gripper" not in trajectory.joint_names or not trajectory.points:
            return None
        target = trajectory.points[-1].positions[
            trajectory.joint_names.index("gripper")
        ]

        # 8f 11-17 (#419): JTC reports success from its own state interface while the
        # physical jaws are still moving; poll fresh vendor feedback for a short while.
        def reached():
            measured = self._hardware_values.get("gripper")
            return (
                measured is not None
                and abs(measured - target) <= self.config.gripper_goal_tolerance_m
            )

        deadline = time.monotonic() + self.config.gripper_settle_s
        with self._condition:
            while not reached():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
        return True

    def _measured_endpoint(self, trajectory):
        """Check raw vendor positions, independent of JTC's result status."""
        if not trajectory.points:
            return False
        self.joints()
        target = dict(zip(trajectory.joint_names, trajectory.points[-1].positions))

        def reached(measured):
            return (
                bool(target)
                and self._gate.get("enabled")
                and all(
                    name in measured
                    and (
                        (name == "gripper" and position <= measured[name])
                        or abs(measured[name] - position)
                        <= (
                            self.config.gripper_goal_tolerance_m
                            if name == "gripper"
                            else self.config.goal_tolerance_rad
                        )
                    )
                    for name, position in target.items()
                )
            )

        # 8f 11-17 (#421): same race as #419. The gripper JTC reports success from its
        # own state while the jaws still move, so a single read failed the "open" stage
        # (closing the gate) although the jaws arrived 0.3 mm from the target. Gripper
        # goals poll fresh feedback for up to gripper_settle_s. Arm goals stay one read.
        deadline = time.monotonic() + (
            self.config.gripper_settle_s if "gripper" in target else 0.0
        )
        with self._condition:
            while True:
                if reached(dict(self._hardware_values)):
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)

    def endpoint_diagnostic(self, trajectory):
        """Capture raw and controller evidence without changing endpoint acceptance."""
        with self._condition:
            measured = dict(self._hardware_values)
            received = self._hardware_time
            stamp = self._hardware_stamp
            gate = deepcopy(self._gate)
            controller = deepcopy(getattr(self, "_trajectory_feedback", {}))
        target = dict(zip(trajectory.joint_names, trajectory.points[-1].positions))
        return {
            "captured_monotonic_s": time.monotonic(),
            "target_rad": target,
            "measured_rad": {name: measured.get(name) for name in target},
            "absolute_error_rad": {
                name: abs(measured[name] - value) if name in measured else None
                for name, value in target.items()
            },
            "tolerance_rad": self.config.goal_tolerance_rad,
            "feedback_received_monotonic_s": received,
            "feedback_stamp_ros_s": stamp,
            "gate": gate,
            "controller_state": controller,
        }

    def epoch(self):
        with self._condition:
            return self._epoch

    def reconcile_control(self, *, preserve_gripper_required=False):
        """Re-align standard controllers after a confirmed stop; never enable motors."""
        if not self._operation.acquire(blocking=False):
            return {"ok": False, "state": "BUSY"}
        try:
            if self._closed or self._uncertain or self._active or self._pending:
                return {
                    "ok": False,
                    "state": "UNAVAILABLE",
                    "reason": "unresolved_execution_requires_reconnect",
                }
            if self.config.expected_hardware_mode != "topics":
                return {"ok": True, "hardware_mode": "mock"}
            if not self._gate.get("motors_enabled", True):
                # Re-arming needs enabled motors; without them the realign wait below
                # only times out (2 x 30 s on 11-17, joint6 fault) (#424).
                return {
                    "ok": False,
                    "state": "UNAVAILABLE",
                    "reason": "motors_disabled_operator_must_clear_fault",
                    "detail": f"gate_reason={self._gate.get('reason')}",
                }
            from controller_manager_msgs.srv import SwitchController
            from realstack.perception.rpent_upstream_views import qpos_bracket_from_history
            from std_srvs.srv import SetBool

            self._publish_stop()
            self.joints()
            if (
                self._uncertain
                or not self._scene_fresh()
                or not self._gate.get("vendor_closed")
            ):
                return {
                    "ok": False,
                    "state": "UNAVAILABLE",
                    "reason": "confirmed_closure_and_fresh_scene_required",
                    "detail": (
                        f"uncertain={self._uncertain};"
                        f"vendor_closed={self._gate.get('vendor_closed')};"
                        + self._scene_stale_detail()
                    ),
                }
            # Evidence arrives at ~20 Hz, so its newest reading is often just older than
            # now - 0.05 s. Re-evaluate on fresh evidence for up to 1 s instead of failing
            # on that race; the stationary proof itself is unchanged (DIVERGENCES #408).
            proof_deadline = time.monotonic() + 1.0
            while True:
                now = time.monotonic()
                evidence = self._feedback_evidence
                failure = None
                if (
                    not evidence.get("all_groups_fresh")
                    or not 0
                    <= now - evidence.get("host_monotonic_s", float("-inf"))
                    <= 0.25
                ):
                    failure = {"ok": False, "reason": "per_group_feedback_unproven"}
                else:
                    bracket, _, reason = qpos_bracket_from_history(
                        evidence.get("q_history"),
                        now - 0.5,
                        now - 0.05,
                        arm_delay_max_s=0.0,
                    )
                    if bracket is None or bracket.delta_linf_rad > 0.001:
                        failure = {
                            "ok": False,
                            "reason": f"stationary_feedback_required:{reason}",
                        }
                if failure is None:
                    break
                if now >= proof_deadline:
                    return failure
                time.sleep(0.02)
            request = SwitchController.Request()
            preserve_gripper = self._gate.get("gripper_alignment") in {
                "aligned",
                "contact_hold",
            }
            if preserve_gripper_required and not preserve_gripper:
                return {
                    "ok": False,
                    "state": "UNAVAILABLE",
                    "reason": "gripper_hold_cannot_be_preserved",
                }
            request.deactivate_controllers = (
                ["arm_controller"]
                if preserve_gripper
                else ["arm_controller", "gripper_controller"]
            )
            request.strictness, request.timeout.sec = 2, 3
            if not self._service("switch_controllers", request).ok:
                return {"ok": False, "reason": "controller_deactivation_failed"}
            # Gate reactivates only after broadcaster/raw state alignment. The
            # standard controller reads that state for its new idle hold point.
            deactivated_at = time.monotonic()
            deadline = deactivated_at + self.config.timeout_s
            while (
                not self._gate.get("can_arm")
                or self._gate.get("controllers_sample_monotonic_s", 0) <= deactivated_at
            ):
                if time.monotonic() >= deadline:
                    return {"ok": False, "reason": "controller_realign_timeout"}
                time.sleep(0.02)
            if not self._gate.get("motors_enabled") or not self._scene_fresh():
                return {"ok": False, "reason": "motors_or_scene_unavailable"}
            response = self._wait(
                self._gate_arm.call_async(SetBool.Request(data=True)), 2.0
            )
            deadline = time.monotonic() + 2.0
            while response.success and not self._gate.get("enabled"):
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
            return {
                "ok": bool(response.success and self._gate.get("enabled")),
                "motors_automatically_enabled": False,
                "physical_stop_verified": False,
                "gripper_force_reference_preserved": preserve_gripper,
            }
        finally:
            self._operation.release()

    def execution_state(self):
        with self._condition:
            return {
                "closed": self._closed,
                "outcome_unknown": self._uncertain,
                "busy": self._operation.locked(),
                "active_goals": len(self._active),
                "pending_goals": len(self._pending),
            }

    def _run(
        self,
        operation,
        *,
        expected_epoch=None,
        check_collision=True,
        require_scene=True,
    ):
        if not self._operation.acquire(blocking=False):
            return {"ok": False, "state": "BUSY", "reason": "motion_in_progress"}
        try:
            if self._closed or self._uncertain:
                raise RuntimeError("motion_client_closed_or_outcome_unknown")
            self.joints()
            if require_scene and (
                getattr(self, "_scene_not_before", 0)
                and self.config.required_scene_cameras
            ):
                # Waiting longer for a post-motion scene is never less safe (#415).
                deadline = time.monotonic() + min(
                    self.config.scene_wait_s, self.config.timeout_s
                )
                while not self._scene_fresh() and time.monotonic() < deadline:
                    if self._closed:
                        break
                    time.sleep(0.02)
            if require_scene and not self._scene_fresh():
                raise RuntimeError(
                            "required_scene_cloud_unavailable_or_stale:"
                            + self._scene_stale_detail()
                        )
            if (
                self.runtime().get("hardware_mode")
                != self.config.expected_hardware_mode
            ):
                raise RuntimeError("nero_runtime_provenance_missing")
            if self.config.expected_hardware_mode == "topics" and (
                not self._gate.get("enabled")
                or time.monotonic() - self._gate_time > self.config.state_max_age_s
            ):
                raise RuntimeError(self._gate_closed_message())
            with self._condition:
                epoch = self._epoch
                if expected_epoch is not None and expected_epoch != epoch:
                    return {
                        "ok": False,
                        "state": "CANCELLED",
                        "reason": "stopped_before_execution_admission",
                    }
            if check_collision:
                validity = self.state_valid()
                if not validity["valid"]:
                    return {
                        "ok": False,
                        "state": "FAILED",
                        "reason": "start_state_in_collision",
                        "contacts": validity["contacts"],
                        "next": "retreat",
                    }
            return operation(epoch)
        finally:
            self._operation.release()

    @staticmethod
    def pose_dict(pose):
        return {
            "position": [pose.position.x, pose.position.y, pose.position.z],
            "quaternion_xyzw": [
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ],
        }

    def cartesian_delta(self, delta, *, rotate=False, target_pose=None):
        from moveit_msgs.action import ExecuteTrajectory
        from moveit_msgs.srv import GetCartesianPath

        vector = np.asarray(delta, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("delta must be a finite three-vector")

        def run(epoch):
            joints = self.joints()
            pose = self.fk(joints)
            if target_pose is not None:
                pose = target_pose
            elif rotate:
                current = Rotation.from_quat(self.pose_dict(pose)["quaternion_xyzw"])
                quat = (Rotation.from_euler("xyz", vector) * current).as_quat()
                (
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w,
                ) = quat.tolist()
            else:
                pose.position.x += float(vector[0])
                pose.position.y += float(vector[1])
                pose.position.z += float(vector[2])
            if self.config.workspace_xyz_bounds is not None:
                bounds = np.asarray(self.config.workspace_xyz_bounds)
                target = np.asarray(self.pose_dict(pose)["position"])
                if np.any(target < bounds[:3]) or np.any(target > bounds[3:]):
                    return {
                        "ok": False,
                        "state": "FAILED",
                        "reason": "tcp_outside_workspace",
                    }
            request = GetCartesianPath.Request()
            request.header.frame_id = self.config.base_frame
            request.start_state = self._robot_state(joints)
            request.group_name = "arm"
            request.link_name = self.config.tcp_link
            request.waypoints = [pose]
            request.max_step = self.config.cartesian_step_m
            request.jump_threshold = 2.0
            request.avoid_collisions = True
            request.max_velocity_scaling_factor = self.config.velocity_scaling
            request.max_acceleration_scaling_factor = self.config.acceleration_scaling
            response = self._service("cartesian", request)
            if response.error_code.val != 1 or response.fraction < 0.999999:
                return {
                    "ok": False,
                    "state": "FAILED",
                    "reason": "cartesian_path_incomplete",
                    "fraction": response.fraction,
                }
            trajectory = response.solution.joint_trajectory
            previous = np.array([joints[name] for name in trajectory.joint_names])
            for point in trajectory.points:
                current = np.asarray(point.positions)
                if (
                    np.max(np.abs(current - previous))
                    > self.config.max_cartesian_joint_step_rad
                ):
                    return {
                        "ok": False,
                        "state": "FAILED",
                        "reason": "cartesian_joint_jump",
                    }
                previous = current
            if not trajectory.points:
                return {"ok": False, "state": "FAILED", "reason": "empty_trajectory"}
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = response.solution
            result = self._action("execute", goal, epoch)
            result["fraction"] = response.fraction
            result["final_tcp_pose"] = self.pose_dict(self.fk())
            return result

        return self._run(run)

    def move_joints(self, target, *, expected_epoch=None):
        from moveit_msgs.action import MoveGroup
        from moveit_msgs.msg import Constraints, JointConstraint

        q = np.asarray(target, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("target must contain seven finite joint angles")

        def run(epoch):
            goal = MoveGroup.Goal()
            goal.request.group_name = "arm"
            goal.request.pipeline_id = "ompl"
            goal.request.num_planning_attempts = 3
            goal.request.allowed_planning_time = 5.0
            goal.request.max_velocity_scaling_factor = self.config.velocity_scaling
            goal.request.max_acceleration_scaling_factor = (
                self.config.acceleration_scaling
            )
            goal.request.start_state = self._robot_state()
            constraints = Constraints()
            constraints.joint_constraints = [
                JointConstraint(
                    joint_name=name,
                    position=float(value),
                    tolerance_above=0.005,
                    tolerance_below=0.005,
                    weight=1.0,
                )
                for name, value in zip(ARM_JOINTS, q)
            ]
            goal.request.goal_constraints = [constraints]
            # A stopped plan cannot later start motion; execution has its own Action.
            goal.planning_options.plan_only = True
            return self._action("move", goal, epoch)

        return self._run(run, expected_epoch=expected_epoch)

    def set_gripper(self, *, open):
        from control_msgs.action import FollowJointTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint

        def run(epoch):
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = ["gripper"]
            point = JointTrajectoryPoint()
            point.positions = [self.config.gripper_open_m if open else 0.0]
            point.time_from_start.sec = 1
            goal.trajectory.points = [point]
            return self._action("gripper", goal, epoch)

        return self._run(run)

    def _vla_planner(self):
        import ruckig
        from realstack.control import online_ruckig as core

        from nero_runtime.ros_vla_planner import VlaPlanner

        if ruckig.__version__ != "0.19.4":
            raise RuntimeError("vla_requires_ruckig_0.19.4")
        if self.config.expected_hardware_mode == "topics":
            return VlaPlanner.from_firmware(
                self.runtime(),
                self._feedback_evidence,
                accel=self.config.vla_acceleration_rad_s2,
                jerk=self.config.vla_jerk_rad_s3,
                core=core,
                use_length=self.config.vla_use_length,
            )
        # The mock uses declared model limits, never claims measured SDK caps.
        bounds = self.runtime().get("joint_limits", {})
        return VlaPlanner(
            core.Limits(
                [bounds[name]["velocity"] for name in ARM_JOINTS],
                self.config.vla_acceleration_rad_s2,
                self.config.vla_jerk_rad_s3,
            ),
            [(bounds[name]["lower"], bounds[name]["upper"]) for name in ARM_JOINTS],
            core=core,
            use_length=self.config.vla_use_length,
        )

    def vla_readiness(self):
        try:
            if self._closed or self._uncertain:
                raise RuntimeError("motion_client_closed_or_outcome_unknown")
            self._vla_planner()
            if self.config.expected_hardware_mode == "topics" and (
                not self._gate.get("enabled")
                or not self._gate.get("arm_position_command_only")
                or time.monotonic() - self._gate_time > self.config.state_max_age_s
            ):
                raise RuntimeError("vla_gate_closed_stale_or_not_position_only")
        except (ImportError, ValueError, RuntimeError, KeyError, TypeError) as error:
            return {"state": "UNAVAILABLE", "reason": str(error)}
        return {
            "state": "AVAILABLE",
            "execution": "jtc_prefix_suffix",
            "execution_use_length": self.config.vla_use_length,
            "inference_mode": self.config.vla_inference_mode,
        }

    def execute_vla(
        self, actions, *, expected_epoch=None, delay_max_s=None, tolerance_rad=None
    ):
        """Single-block entry using the continuous session's stationary fallback."""
        from nero_runtime.ros_vla_execute import execute_stationary_block

        return self._run(
            lambda epoch: execute_stationary_block(
                self,
                actions,
                epoch=epoch,
                delay_max_s=delay_max_s,
                tolerance_rad=tolerance_rad,
            ),
            expected_epoch=expected_epoch,
            check_collision=False,
            require_scene=False,
        )

    def run_vla_session(self, operation, *, expected_epoch, delay_max_s, tolerance_rad):
        from nero_runtime.ros_vla_session import VlaExecution

        def run(epoch):
            if any(getattr(self, "_controller_goal_ids", {}).values()):
                return {
                    "ok": False,
                    "state": "BUSY",
                    "reason": "controller_goal_already_active",
                }
            return operation(
                VlaExecution(
                    self, epoch, delay_max_s=delay_max_s, tolerance_rad=tolerance_rad
                )
            )

        return self._run(
            run,
            expected_epoch=expected_epoch,
            check_collision=False,
            require_scene=False,
        )

    def execute_qpos(self, actions, *, control_hz=30.0, expected_epoch=None):
        from moveit_msgs.action import ExecuteTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint

        from nero_runtime.contracts import validate_actions

        values = validate_actions(actions)
        if not math.isfinite(control_hz) or control_hz <= 0:
            raise ValueError("control_hz must be finite and positive")

        def run(epoch):
            joints = self.joints()
            goal = ExecuteTrajectory.Goal()
            trajectory = goal.trajectory.joint_trajectory
            trajectory.joint_names = list(ARM_JOINTS) + ["gripper"]
            previous = np.array([joints[name] for name in trajectory.joint_names])
            targets = values.copy()
            targets[:, 7] *= self.config.gripper_width_m
            self._check_qpos_dynamics(targets, previous, control_hz)
            initial = JointTrajectoryPoint(positions=previous.tolist())
            trajectory.points = [initial]
            for i, target in enumerate(targets):
                limits = self.runtime().get("joint_limits", {})
                for name, value in zip(trajectory.joint_names, target):
                    bounds = limits.get(name)
                    if (
                        bounds is None
                        or not bounds["lower"] <= value <= bounds["upper"]
                    ):
                        raise ValueError(
                            f"VLA target outside URDF joint limits: {name}"
                        )
                # Reuse MoveIt's collision checker along each joint segment.
                samples = max(1, int(np.ceil(np.max(np.abs(target - previous)) / 0.02)))
                for sample in np.linspace(previous, target, samples + 1)[1:]:
                    state = dict(zip(trajectory.joint_names, map(float, sample)))
                    if not self.state_valid(state)["valid"]:
                        return {
                            "ok": False,
                            "state": "FAILED",
                            "reason": "trajectory_in_collision",
                        }
                point = JointTrajectoryPoint(positions=target.tolist())
                stamp = int(round((i + 1) / control_hz * 1e9))
                point.time_from_start.sec, point.time_from_start.nanosec = divmod(
                    stamp, 1_000_000_000
                )
                trajectory.points.append(point)
                previous = target
            return self._action("execute", goal, epoch)

        return self._run(run, expected_epoch=expected_epoch)

    def _check_qpos_dynamics(self, targets, start, control_hz):
        names = [*ARM_JOINTS, "gripper"]
        limits = self.runtime().get("joint_limits", {})
        velocities = np.diff(np.vstack([start, targets]), axis=0) * control_hz
        accelerations = (
            np.diff(np.vstack([np.zeros(8), velocities, np.zeros(8)]), axis=0)
            * control_hz
        )
        for column, name in enumerate(names):
            bounds = limits.get(name, {})
            if not bounds.get("velocity") or not bounds.get("acceleration"):
                raise RuntimeError(f"VLA dynamics limits unavailable: {name}")
            if np.max(np.abs(velocities[:, column])) > bounds["velocity"]:
                raise ValueError(f"VLA sampled velocity exceeds model limit: {name}")
            if np.max(np.abs(accelerations[:, column])) > bounds["acceleration"]:
                raise ValueError(
                    f"VLA sampled acceleration exceeds model limit: {name}"
                )

    def _publish_stop(self):
        from std_msgs.msg import String

        if self.config.expected_hardware_mode == "topics":
            from std_srvs.srv import SetBool

            try:
                if not self._gate_arm.wait_for_service(timeout_sec=0.2):
                    raise TimeoutError("Command gate service unavailable during stop")
                requested = time.monotonic()
                response = self._wait(
                    self._gate_arm.call_async(SetBool.Request(data=False)), 1.0
                )
                if not response.success:
                    raise RuntimeError("Command gate rejected close request")
                deadline = time.monotonic() + 1.0
                while (
                    self._gate_time < requested
                    or self._gate.get("enabled")
                    or not self._gate.get("vendor_closed")
                    or self._gate.get("vendor_open_pending")
                ):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "Vendor command closure was not acknowledged"
                        )
                    time.sleep(0.01)
            except Exception:
                self._uncertain = True

        # Humble ExecuteTrajectory cancellation alone does not stop execution
        # (moveit/moveit2#2808). Reuse MoveIt's trajectory execution event.
        self._stop_pub.publish(String(data="stop"))

    def _cancel_late_goal(self, future):
        try:
            handle = future.result()
            if handle.accepted:
                # This callback runs on the ROS executor needed by gate services.
                threading.Thread(
                    target=self._cancel_accepted_goal, args=(handle,), daemon=True
                ).start()
        except Exception:
            self._uncertain = True

    def _cancel_accepted_goal(self, handle):
        try:
            self._publish_stop()
        except Exception:
            self._uncertain = True
        try:
            handle.cancel_goal_async()
        except Exception:
            self._uncertain = True

    def stop(self):
        with self._condition:
            self._epoch += 1
            active = dict(self._active)
            pending = dict(self._pending)
        stop_error = None
        try:
            self._publish_stop()
        except Exception as error:
            self._uncertain = True
            stop_error = str(error)
        deadline = time.monotonic() + 5.0
        receipts = []
        cancellations = []

        def cancel(token, handle, result_future, name):
            receipt = {"action": name, "accepted": True, "cancel_requested": True}
            receipts.append(receipt)
            try:
                cancelled = handle.cancel_goal_async()
            except Exception as error:
                cancelled = None
                receipt["cancel_error"] = str(error)
            cancellations.append((token, result_future, cancelled, receipt))

        # Request every accepted cancellation before waiting for any response.
        for token, (handle, result_future, name) in active.items():
            cancel(token, handle, result_future, name)
        for token, name in pending.items():
            try:
                handle = self._wait(token, max(0.0, deadline - time.monotonic()))
                if handle.accepted:
                    cancel(token, handle, handle.get_result_async(), name)
                else:
                    receipts.append({
                        "action": name,
                        "accepted": False,
                        "terminal": True,
                        "cancel_requested": False,
                    })
                    with self._condition:
                        self._pending.pop(token, None)
            except Exception as error:
                self._uncertain = True
                token.add_done_callback(self._cancel_late_goal)
                receipts.append({
                    "action": name,
                    "accepted": None,
                    "terminal": False,
                    "cancel_requested": False,
                    "error": str(error),
                })
        for token, result_future, cancelled, receipt in cancellations:
            try:
                if cancelled is not None:
                    try:
                        self._wait(cancelled, max(0.0, deadline - time.monotonic()))
                    except Exception as error:
                        receipt["cancel_error"] = str(error)
                result = self._wait(
                    result_future, max(0.0, deadline - time.monotonic())
                )
                error = result.result.error_code
                code = error.val if hasattr(error, "val") else int(error)
                receipt.update(
                    terminal=result.status in (4, 5, 6),
                    cancelled=result.status == 5 or code == -7,
                    error_code=code,
                    action_status=result.status,
                )
                if receipt["terminal"]:
                    with self._condition:
                        self._active.pop(token, None)
                        self._pending.pop(token, None)
                else:
                    self._uncertain = True
            except Exception as error:
                self._uncertain = True
                receipt.update(terminal=False, error=str(error))
        response = {
            "ok": not self._uncertain and all(item["terminal"] for item in receipts),
            "cancel_requested": any(item["cancel_requested"] for item in receipts),
            "outcome_unknown": self._uncertain,
            "physical_stop_verified": False,
            "goals": receipts,
            "stop_error": stop_error,
        }
        if len(receipts) == 1:
            response.update({
                key: receipts[0][key]
                for key in ("cancelled", "error_code", "action_status")
                if key in receipts[0]
            })
        return response

    def close(self, *, stop=True):
        if self._closed:
            return
        self._closed = True
        try:
            if stop:
                self.stop()
        finally:
            self._closed = True
            self._executor.shutdown(timeout_sec=3.0)
            self._thread.join(timeout=3.0)
            for client in self._actions.values():
                client.destroy()
            self.node.destroy_node()
            self.context.shutdown()
