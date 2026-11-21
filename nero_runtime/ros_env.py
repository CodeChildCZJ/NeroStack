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

"""Attach Loom's NERO tools directly to ROS motion and RGB-D/TF topics."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import threading
import time
from collections import deque
from dataclasses import fields
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from nero_runtime.contracts import MODEL_SPEC
from nero_runtime.errors import CapabilityUnavailable
from nero_runtime.ros_motion import (
    ARM_JOINTS,
    GATE_ORDERLY_CLOSE_REASONS,
    RosMotionClient,
    RosMotionConfig,
)
from nero_runtime.task_evidence import SensorTaskEvaluator


RESETTLE_AFTER_S = 3.0  # well inside vendor q_history retention (vendor_feedback.py)
GRIPPER_STROKE_M = 0.1  # URDF / physical stroke; the real stop is 0.0961 m, above gripper_open_m

class RosCameraSource:
    """Keep aligned RGB-D samples and resolve TF at their capture timestamp."""

    def __init__(self, motion, config=None, *, cameras=("cam_high", "cam_wrist")):
        from cv_bridge import CvBridge
        from message_filters import ApproximateTimeSynchronizer, SimpleFilter
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import String
        from tf2_ros import Buffer, TransformListener

        self.motion = motion
        if (
            motion.config.expected_hardware_mode == "topics"
            and motion.node.get_parameter("use_sim_time").value
        ):
            raise ValueError(
                "Physical camera capture requires the host system ROS clock"
            )
        self.config = config or {}
        self._bridge = CvBridge()
        self._lock = threading.RLock()
        if not cameras or not set(cameras) <= {"cam_high", "cam_wrist"}:
            raise ValueError("Expected NERO scene camera names")
        self._samples = {name: {} for name in cameras}
        self._paired = {}
        self._policy_history = {name: deque(maxlen=30) for name in self._samples}
        self._filters = {}
        self._synchronizers = []
        self._tf = Buffer(node=motion.node)
        self._listener = TransformListener(self._tf, motion.node)
        self._subscriptions = []
        self._history = {}
        self._subscriptions.append(
            motion.node.create_subscription(
                String, "/nero/feedback_evidence", self._receive_history, 1
            )
        )
        for camera in self._samples:
            settings = self.config.get(camera, {})
            for stream in ("rgb", "depth"):
                self._filters[(camera, stream)] = SimpleFilter()
            synchronizer = ApproximateTimeSynchronizer(
                [self._filters[(camera, stream)] for stream in ("rgb", "depth")],
                queue_size=10,
                slop=float(settings.get("max_sync_s", 0.05)),
            )
            synchronizer.registerCallback(
                lambda rgb, depth, c=camera: self._receive_pair(c, rgb, depth)
            )
            self._synchronizers.append(synchronizer)
            for stream, message_type, suffix in (
                ("rgb", Image, "image_raw"),
                ("depth", Image, "depth_registered"),
                ("info", CameraInfo, "camera_info"),
            ):
                topic = settings.get(f"{stream}_topic", f"/nero/{camera}/{suffix}")
                self._subscriptions.append(
                    motion.node.create_subscription(
                        message_type,
                        topic,
                        lambda message, c=camera, s=stream: self._receive(
                            c, s, message
                        ),
                        qos_profile_sensor_data,
                    )
                )
            if settings.get("policy_rgb_topic"):
                self._subscriptions.append(
                    motion.node.create_subscription(
                        Image,
                        settings["policy_rgb_topic"],
                        lambda message, c=camera: self._receive(
                            c, "policy_rgb", message
                        ),
                        qos_profile_sensor_data,
                    )
                )
            if settings.get("color_info_url"):
                self._subscriptions.append(
                    motion.node.create_subscription(
                        CameraInfo,
                        settings.get(
                            "raw_color_info_topic",
                            f"{settings.get('input_namespace', '/' + camera).rstrip('/')}/color/camera_info",
                        ),
                        lambda message, c=camera: self._receive(c, "raw_info", message),
                        qos_profile_sensor_data,
                    )
                )

    def _timed_sample(self, message):
        received = time.monotonic()
        age = self.motion.node.get_clock().now().nanoseconds * 1e-9 - self._stamp(
            message
        )
        captured = received - age if self._stamp(message) > 0 and age >= 0 else None
        return message, received, captured

    def _receive_history(self, message):
        try:
            value = json.loads(message.data)
            if not isinstance(value, dict):
                return
        except (ValueError, TypeError):
            return
        with self._lock:
            self._history = value

    def _capture_joints(self, settings, rgb_capture, depth_capture):
        from realstack.perception.rpent_upstream_views import qpos_bracket_from_history

        required = (
            "arm_delay_max_s",
            "capture_uncertainty_s",
            "qpos_static_tolerance_rad",
        )
        if any(settings.get(key) is None for key in required):
            raise ValueError("unavailable_wrist_timing_not_measured")
        delay, uncertainty, tolerance = (float(settings[key]) for key in required)
        if (
            not np.isfinite([delay, uncertainty, tolerance]).all()
            or min(delay, uncertainty, tolerance) < 0
        ):
            raise ValueError("Invalid measured wrist timing or joint tolerance")
        if rgb_capture is None or depth_capture is None:
            raise ValueError("unavailable_wrist_capture_time_missing")
        before = min(rgb_capture, depth_capture) - uncertainty
        after = max(rgb_capture, depth_capture) + uncertainty
        deadline = time.monotonic() + 0.5
        while True:
            with self._lock:
                history = dict(self._history)
            if (
                history.get("sdk_revision")
                != "d90e234ba8e408cfa964b38aa9120b3131fc9f85"
                or not history.get("all_groups_fresh")
                or not 0
                <= time.monotonic() - history.get("host_monotonic_s", float("-inf"))
                <= 0.25
            ):
                raise ValueError("unavailable_wrist_per_group_feedback_unproven")
            bracket, q, reason = qpos_bracket_from_history(
                history.get("q_history"), before, after, arm_delay_max_s=delay
            )
            if bracket is not None:
                break
            if time.monotonic() >= deadline:
                raise ValueError(f"unavailable_wrist_not_bracketed:{reason}")
            time.sleep(0.02)
        if bracket.delta_linf_rad > tolerance:
            raise ValueError("unavailable_wrist_arm_moved_during_capture")
        return dict(zip(ARM_JOINTS, q))

    def _wrist_transform(self, settings, rgb_capture, depth_capture):
        from nero_runtime.calibration import checked_transform

        pose = self.motion.fk(
            self._capture_joints(settings, rgb_capture, depth_capture),
            link="flange_link",
        )
        flange = np.eye(4)
        flange[:3, :3] = Rotation.from_quat([
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ]).as_matrix()
        flange[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
        return checked_transform(
            settings, "cam_wrist", self.motion.runtime().get("flange_source"), flange
        )

    def _receive(self, camera, stream, message):
        with self._lock:
            self._samples[camera][stream] = self._timed_sample(message)
            if stream == "policy_rgb":
                self._policy_history[camera].append(self._samples[camera][stream])
        image_filter = self._filters.get((camera, stream))
        if image_filter is not None:
            image_filter.signalMessage(message)

    def _receive_pair(self, camera, rgb, depth):
        with self._lock:
            self._paired[camera] = {
                "rgb": self._timed_sample(rgb),
                "depth": self._timed_sample(depth),
            }

    @staticmethod
    def _stamp(message):
        return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9

    def _fresh_samples(self, timeout_s, not_before_monotonic_s=None):
        deadline = time.monotonic() + timeout_s
        replay = self.motion.runtime().get("rgb_source") == "recorded_replay"
        while True:
            with self._lock:
                samples = {name: dict(value) for name, value in self._samples.items()}
                pairs = dict(self._paired)
            now = time.monotonic()
            missing = None
            for camera, streams in samples.items():
                settings = self.config.get(camera, {})
                max_age = float(settings.get("max_age_s", 1.0))
                pair = pairs.get(camera)
                if pair and all(
                    captured is not None
                    and 0 <= now - captured <= max_age
                    and (
                        not_before_monotonic_s is None
                        or captured
                        >= not_before_monotonic_s
                        + float(settings.get("capture_uncertainty_s") or 0.0)
                    )
                    for _, _, captured in pair.values()
                ):
                    streams.update(pair)
                if "rgb" not in streams:
                    missing = f"RGB unavailable: {camera}"
                    break
                _, received, captured = streams["rgb"]
                if now - received > max_age or (
                    not replay
                    and (captured is None or not 0 <= now - captured <= max_age)
                ):
                    missing = f"RGB stale: {camera} received_age={now - received:.3f}s capture_age={None if captured is None else round(now - captured, 3)}s"
                    break
                if not_before_monotonic_s is not None:
                    uncertainty = settings.get("capture_uncertainty_s")
                    if (
                        uncertainty is None
                        and self.motion.runtime().get("hardware_mode") == "mock"
                    ):
                        uncertainty = 0.0
                    if (
                        uncertainty is None
                        or not np.isfinite(uncertainty)
                        or uncertainty < 0
                    ):
                        raise RuntimeError(f"capture_uncertainty_not_measured:{camera}")
                    boundary = not_before_monotonic_s + uncertainty
                    if replay or any(
                        streams.get(stream, (None, None, None))[2] is None
                        or streams[stream][2] < boundary
                        for stream in ("rgb", "depth")
                        if stream in streams or stream == "rgb"
                    ):
                        missing = f"post_motion_capture_unavailable:{camera}:boundary={boundary},rgb={captured},depth={streams.get('depth', (None, None, None))[2]}"
                        break
                if self.config.get(camera, {}).get("policy_rgb_topic"):
                    policy = streams.get("policy_rgb")
                    with self._lock:
                        history = tuple(self._policy_history.get(camera, ()))
                    if history:
                        policy = min(
                            history,
                            key=lambda sample: abs(
                                self._stamp(sample[0]) - self._stamp(streams["rgb"][0])
                            ),
                        )
                        streams["policy_rgb"] = policy
                    if (
                        policy is None
                        or policy[2] is None
                        or now - policy[2] > max_age
                        or abs(self._stamp(policy[0]) - self._stamp(streams["rgb"][0]))
                        > float(self.config[camera].get("max_sync_s", 0.05))
                    ):
                        missing = (
                            f"Policy RGB missing, stale or not synchronized: {camera}"
                        )
                        break
            if missing is None:
                return samples, now, replay
            if now >= deadline:
                raise RuntimeError(missing)
            # Allow a new frame to arrive without accepting an expired cached frame.
            time.sleep(min(0.02, deadline - now))

    def snapshot(self, *, timeout_s=2.0, not_before_monotonic_s=None):
        from rclpy.duration import Duration
        from rclpy.time import Time

        samples, now, replay = self._fresh_samples(timeout_s, not_before_monotonic_s)
        views = {}
        for camera, streams in samples.items():
            settings = self.config.get(camera, {})
            max_age = float(settings.get("max_age_s", 1.0))
            rgb_message, _, rgb_capture = streams["rgb"]
            rgb = self._bridge.imgmsg_to_cv2(
                rgb_message, desired_encoding="rgb8"
            ).copy()
            depth = np.full(rgb.shape[:2], np.nan, dtype=np.float32)
            K = None
            reason = "aligned_depth_or_camera_info_missing"
            geometry_valid = False
            quality, k_evidence = "unknown_unverified", None
            depth_capture = None
            if "depth" in streams and "info" in streams:
                depth_message, depth_rx, depth_capture = streams["depth"]
                info, _, _ = streams["info"]
                aligned = (
                    depth_message.header.frame_id
                    == rgb_message.header.frame_id
                    == info.header.frame_id
                    and (depth_message.height, depth_message.width) == rgb.shape[:2]
                    and (info.height, info.width) == rgb.shape[:2]
                    and abs(self._stamp(depth_message) - self._stamp(rgb_message))
                    <= float(settings.get("max_sync_s", 0.05))
                    and now - depth_rx <= max_age
                    and depth_capture is not None
                    and now - depth_capture <= max_age
                )
                if aligned and depth_message.encoding in {"16UC1", "32FC1"}:
                    depth = self._bridge.imgmsg_to_cv2(depth_message).astype(np.float32)
                    if depth_message.encoding == "16UC1":
                        depth *= 0.001
                    depth[(depth <= 0) | ~np.isfinite(depth)] = np.nan
                    intrinsic = np.asarray(info.k).reshape(3, 3)
                    projection = np.asarray(info.p).reshape(3, 4)
                    K = intrinsic.tolist()
                    from nero_runtime.camera_calibration import camera_geometry

                    problem, quality, k_evidence = camera_geometry(
                        settings,
                        info,
                        streams.get("raw_info", (None,))[0],
                        mock=self.motion.runtime().get("hardware_mode") == "mock",
                    )
                    geometry_valid = (
                        problem is None
                        and np.isfinite(intrinsic).all()
                        and np.isfinite(projection).all()
                        and intrinsic[0, 0] > 0
                        and intrinsic[1, 1] > 0
                        and np.allclose(intrinsic[2], [0, 0, 1])
                        and np.allclose(intrinsic[[0, 1], [1, 0]], 0)
                        and np.allclose(projection[:, :3], intrinsic)
                        and np.allclose(projection[:, 3], 0)
                        and not any(info.d)
                        and not replay
                    )
                    reason = (
                        None
                        if geometry_valid
                        else problem or "intrinsics_unverified_or_image_not_rectified"
                    )
                else:
                    reason = "RGB_depth_frame_shape_or_time_mismatch"
            transform = None
            transform_source = None
            projection_reason = "handeye_not_validated"
            identity_matches = (
                bool(settings.get("serial"))
                and settings.get("serial") == settings.get("calibration_serial")
                and settings.get("calibration_frame_id") == rgb_message.header.frame_id
            )
            if (
                settings.get("calibration_validated", False)
                and identity_matches
                and geometry_valid
                and camera != "cam_wrist"
            ):
                try:
                    tf = self._tf.lookup_transform(
                        self.motion.config.base_frame,
                        rgb_message.header.frame_id,
                        Time.from_msg(rgb_message.header.stamp),
                        timeout=Duration(seconds=0.2),
                    ).transform
                    matrix = np.eye(4)
                    matrix[:3, :3] = Rotation.from_quat([
                        tf.rotation.x,
                        tf.rotation.y,
                        tf.rotation.z,
                        tf.rotation.w,
                    ]).as_matrix()
                    matrix[:3, 3] = [
                        tf.translation.x,
                        tf.translation.y,
                        tf.translation.z,
                    ]
                    transform = matrix.tolist()
                    transform_source = "ros_tf_at_capture"
                    projection_reason = None
                except Exception as error:
                    projection_reason = (
                        f"capture_time_TF_unavailable:{type(error).__name__}"
                    )
            if camera == "cam_wrist":
                projection_reason = "unavailable_wrist_not_bracketed"
            if (
                geometry_valid
                and identity_matches
                and settings.get("calibration_validated")
            ):
                try:
                    if camera == "cam_wrist":
                        transform, transform_source = self._wrist_transform(
                            settings, rgb_capture, depth_capture
                        )
                        transform = transform.tolist()
                        projection_reason = None
                    elif self.motion.runtime().get(
                        "hardware_mode"
                    ) != "mock" or settings.get("handeye_artifact"):
                        from nero_runtime.calibration import checked_transform

                        matrix, transform_source = checked_transform(
                            settings, camera, self.motion.runtime().get("flange_source")
                        )
                        transform, projection_reason = matrix.tolist(), None
                except (ValueError, RuntimeError, ImportError) as error:
                    transform, projection_reason = None, str(error)
            if replay:
                projection_reason = "recorded_RGB_has_no_live_depth_or_handeye"
            views[camera] = {
                "rgb": rgb,
                "depth": depth,
                "camera_meta": {
                    "capture_id": f"{rgb_message.header.frame_id}:{rgb_message.header.stamp.sec}:{rgb_message.header.stamp.nanosec}",
                    "width": rgb.shape[1],
                    "height": rgb.shape[0],
                    "serial": settings.get("serial"),
                    "intrinsic_K": K,
                    "distortion_model": "none" if geometry_valid else "unknown",
                    "distortion_coeffs": [0.0] * 5 if geometry_valid else None,
                    "K_quality": quality,
                    "K_evidence": k_evidence,
                    "pair_dt_s": None
                    if depth_capture is None
                    else abs(self._stamp(depth_message) - self._stamp(rgb_message)),
                    "depth_stamp_ros_s": None
                    if depth_capture is None
                    else self._stamp(depth_message),
                    "depth_stamp_ros_ns": None
                    if depth_capture is None
                    else depth_message.header.stamp.sec * 1_000_000_000
                    + depth_message.header.stamp.nanosec,
                    "camera_geometry_valid": geometry_valid,
                    "camera_geometry_limitation": reason,
                    "projection_valid": transform is not None,
                    "projection_limitation": projection_reason,
                    "cam2world_cv": transform,
                    "cam2world_source": transform_source
                    if transform is not None
                    else None,
                    "world_frame": self.motion.config.base_frame,
                    "rgb_t_capture_monotonic_s": None if replay else rgb_capture,
                    "depth_t_capture_monotonic_s": depth_capture,
                    "rgb_age_s": None if replay else now - rgb_capture,
                    "depth_age_s": None
                    if depth_capture is None
                    else now - depth_capture,
                    "frame_age_s": None if replay else now - rgb_capture,
                    "camera_timeout_s": settings.get("max_age_s", 1.0),
                    "time_base": "host_monotonic",
                    "not_before_monotonic_s": not_before_monotonic_s,
                    "capture_uncertainty_s": settings.get("capture_uncertainty_s"),
                },
            }
            if "policy_rgb" in streams:
                views[camera]["policy_rgb"] = self._bridge.imgmsg_to_cv2(
                    streams["policy_rgb"][0], desired_encoding="rgb8"
                ).copy()
        return views

    def policy_snapshot(self, *, timeout_s=0.5, not_before_monotonic_s=None):
        """Raw RGB plus capture-bracketed qpos, without stationary geometry."""
        from realstack.perception.rpent_upstream_views import qpos_bracket_from_history

        deadline = time.monotonic() + timeout_s
        reason = "policy_capture_unavailable"
        while time.monotonic() < deadline:
            with self._lock:
                samples = {
                    name: dict(streams) for name, streams in self._samples.items()
                }
                history = dict(self._history)
            now = time.monotonic()
            try:
                if self.motion.runtime().get("rgb_source") == "recorded_replay":
                    raise ValueError("moving_policy_requires_live_capture_times")
                if (
                    history.get("sdk_revision")
                    != "d90e234ba8e408cfa964b38aa9120b3131fc9f85"
                    or not history.get("all_groups_fresh")
                    or not 0
                    <= now - history.get("host_monotonic_s", float("-inf"))
                    <= 0.25
                ):
                    raise ValueError("moving_policy_feedback_unproven")
                frames, captures, evidence, qpos_by_camera = {}, {}, {}, {}
                for camera, streams in samples.items():
                    settings = self.config.get(camera, {})
                    if not settings.get("policy_rgb_topic"):
                        raise ValueError(
                            f"moving_policy_raw_rgb_not_configured:{camera}"
                        )
                    sample = streams.get("policy_rgb")
                    if sample is None or sample[2] is None:
                        raise ValueError(f"moving_policy_capture_time_missing:{camera}")
                    message, _, capture = sample
                    uncertainty = float(settings["capture_uncertainty_s"])
                    arm_delay = float(settings["arm_delay_max_s"])
                    gripper_delay = float(settings["gripper_delay_max_s"])
                    if (
                        not np.isfinite([uncertainty, arm_delay, gripper_delay]).all()
                        or min(uncertainty, arm_delay, gripper_delay) < 0
                    ):
                        raise ValueError("moving_policy_invalid_measured_timing")
                    if not 0 <= now - capture <= float(settings.get("max_age_s", 1.0)):
                        raise ValueError(f"moving_policy_rgb_stale:{camera}")
                    if (
                        not_before_monotonic_s is not None
                        and capture - uncertainty <= not_before_monotonic_s
                    ):
                        raise ValueError(f"moving_policy_old_frame:{camera}")
                    arm, q, error = qpos_bracket_from_history(
                        history.get("q_history"),
                        capture - uncertainty,
                        capture + uncertainty,
                        arm_delay_max_s=arm_delay,
                    )
                    gripper, width, grip_error = qpos_bracket_from_history(
                        history.get("gripper_history"),
                        capture - uncertainty,
                        capture + uncertainty,
                        arm_delay_max_s=gripper_delay,
                    )
                    if arm is None or gripper is None:
                        raise ValueError(
                            f"moving_policy_not_bracketed:{error or grip_error}"
                        )
                    if (
                        q.shape != (7,)
                        or width.shape != (1,)
                        or not np.isfinite(q).all()
                        or not np.isfinite(width).all()
                    ):
                        raise ValueError("moving_policy_qpos_invalid")
                    image = self._bridge.imgmsg_to_cv2(
                        message, desired_encoding="rgb8"
                    ).copy()
                    if (
                        image.ndim != 3
                        or image.shape[2] != 3
                        or image.dtype != np.uint8
                    ):
                        raise ValueError("moving_policy_rgb_invalid")
                    frames[camera], captures[camera] = image, capture
                    qpos_by_camera[camera] = np.r_[
                        q,
                        np.clip(
                            width[0] / self.motion.config.gripper_width_m, 0.0, 1.0
                        ),
                    ]
                    evidence[camera] = {
                        "capture_monotonic_s": capture,
                        "capture_uncertainty_s": uncertainty,
                        "arm_delta_bound_rad": arm.delta_linf_rad,
                        "gripper_delta_bound_m": gripper.delta_linf_rad,
                        "source": "vendor_history_capture_bracket",
                        "stream_id": history.get("stream_id"),
                    }
                if set(frames) != {"cam_high", "cam_wrist"}:
                    raise ValueError("moving_policy_requires_both_cameras")
                if max(captures.values()) - min(captures.values()) > min(
                    float(self.config[c].get("max_sync_s", 0.05)) for c in captures
                ):
                    raise ValueError("moving_policy_cameras_not_synchronized")
                return {
                    "snapshot_id": uuid4().hex,
                    "frames": frames,
                    "state": {"joint_position": qpos_by_camera["cam_high"]},
                    "capture_monotonic_s": captures["cam_high"],
                    "latest_capture_monotonic_s": max(captures.values()),
                    "capture_evidence": evidence,
                    "camera_qpos": qpos_by_camera,
                }
            except (ValueError, KeyError, TypeError) as error:
                reason = str(error)
            time.sleep(0.01)
        raise RuntimeError(reason)

    def capture_joints(self, views, not_before_monotonic_s=None):
        """Use one stationary arm bracket spanning every RGB-D exposure."""
        if self.motion.config.expected_hardware_mode == "mock":
            return self.motion.joints(), {"source": "mock_current_state"}
        settings = [self.config.get(name, {}) for name in views]
        required = (
            "arm_delay_max_s",
            "capture_uncertainty_s",
            "qpos_static_tolerance_rad",
        )
        if any(value.get(key) is None for value in settings for key in required):
            raise RuntimeError("observation_arm_and_camera_timing_not_measured")
        timing = {key: max(value[key] for value in settings) for key in required}
        timing["qpos_static_tolerance_rad"] = min(
            value["qpos_static_tolerance_rad"] for value in settings
        )
        captures = [
            view["camera_meta"].get(key)
            for view in views.values()
            for key in ("rgb_t_capture_monotonic_s", "depth_t_capture_monotonic_s")
        ]
        if any(value is None for value in captures):
            raise RuntimeError("observation_capture_time_missing")
        start, end = min(captures), max(captures)
        if not_before_monotonic_s is not None:
            start = min(start, not_before_monotonic_s)
        joints = self._capture_joints(timing, start, end)
        return joints, {
            "source": "stationary_vendor_history",
            "interval_monotonic_s": [start, end],
            "not_before_monotonic_s": not_before_monotonic_s,
        }

    def close(self):
        for subscription in self._subscriptions:
            self.motion.node.destroy_subscription(subscription)
        self._subscriptions.clear()
        self._listener.unregister()


class RosNeroEnvClient:
    """Loom Env interface; ROS owns planning, controllers, execution and state."""

    def __init__(
        self,
        *,
        task_id,
        task_language=None,
        max_episode_steps=1000,
        config=None,
        motion=None,
        policy=None,
    ):
        settings = config or {}
        allowed = {item.name for item in fields(RosMotionConfig)}
        motion_settings = settings.get("motion", {})
        if set(motion_settings) - allowed:
            raise ValueError(
                f"Unknown ROS motion settings: {set(motion_settings) - allowed}"
            )
        self.task_evaluator = SensorTaskEvaluator(settings.get("task"))
        self.motion = motion or RosMotionClient(RosMotionConfig(**motion_settings))
        self.cameras = None
        self._task_language = task_language or task_id.replace("_", " ")
        self._episode = uuid4().hex
        self._steps = 0
        self._steps_known = True
        self._limit = int(max_episode_steps)
        self._recovery = settings.get("recovery_q")
        self._cartesian_validated = (
            bool(settings.get("tcp_validated"))
            and bool(settings.get("workspace_validated"))
            and self.motion.config.workspace_xyz_bounds is not None
        )
        self._stop_generation = 0
        self._policy_worker = None
        self._policy = policy
        self._motion_done_at = None
        self._motion_epoch = 0
        self._needs_settle = False
        self._holding_object = False
        self._run_start_gate = None  # run-start reconcile result (#424)
        try:
            self.cameras = RosCameraSource(self.motion, settings.get("cameras"))
            if self._policy is None and settings.get("policy"):
                self._attach_policy(settings["policy"])
        except BaseException:
            if self.cameras is not None:
                self.cameras.close()
            if self._policy_worker is not None:
                self._policy_worker.close()
            if motion is None:
                self.motion.close()
            raise
        self._closed = False
        self.last_obs = {}
        self.last_info = {}

    def _attach_policy(self, policy_config):
        from openpi_client import image_tools
        from realstack.apps.rpent_openpi_worker import NeroOpenPIWorker
        from realstack.core.clock import MonotonicClock
        from realstack.policy.transport import OpenpiWsClient
        from realstack.rpent.openpi_provider import NeroOpenPIProvider

        transport = OpenpiWsClient(policy_config["host"], int(policy_config["port"]))
        self._policy_worker = NeroOpenPIWorker(transport, MonotonicClock())
        provider = NeroOpenPIProvider(
            self._policy_worker.submit,
            server_metadata=self._policy_worker.server_metadata,
        )

        def infer(observation, task, _reference):
            # Match server letterboxing before upload; retain raw capture evidence.
            policy_observation = dict(observation)
            policy_observation["frames"] = {
                name: image_tools.resize_with_pad(observation["frames"][name], 224, 224)
                for name in MODEL_SPEC.camera_order
            }
            return provider.submit(policy_observation, task).result(30.0)

        self._policy = infer

    # Gate reasons left by an orderly stop (previous run's close, request_stop) or a
    # fresh gate node; a fault, stale feedback or a VLA clamp is not in this set.
    _RUN_START_RECONCILE_REASONS = GATE_ORDERLY_CLOSE_REASONS

    def wait_ready(self, timeout_s=60.0):
        self.motion.wait_ready(timeout_s)
        self._adopt_run_start_state()
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                observation = self.observe()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        self._run_start_reconcile()
        return observation

    def _run_start_reconcile(self):
        """Re-arm the gate once at run start after an orderly stop (#424).

        Every run began with the gate closed by the previous run's stop, so the
        planner's first motion always failed and its next turn was reconcile_control
        (48 gate-closed failures in 36 runs on 11-17). This runs that same call, with
        all of its checks (stationary proof, fresh scene, motors already enabled;
        it never enables motors); a failure only leaves the gate closed as before.
        """
        if self.motion.config.expected_hardware_mode != "topics":
            return
        gate = dict(self.motion._gate)
        if gate.get("enabled") or gate.get("reason") not in (
            self._RUN_START_RECONCILE_REASONS
        ):
            return
        # A fresh client may not have received a scene state yet; wait for it as
        # every motion does (scene_wait_s) instead of failing reconcile's check.
        scene_fresh = getattr(self.motion, "_scene_fresh", None)
        if scene_fresh is not None:
            deadline = time.monotonic() + self.motion.config.scene_wait_s
            while not scene_fresh() and time.monotonic() < deadline:
                time.sleep(0.05)
        try:
            result = self.motion.reconcile_control(
                preserve_gripper_required=self._holding_object
            )
        except Exception as error:  # noqa: BLE001 - the planner can still reconcile
            result = {"ok": False, "reason": repr(error)}
        self._run_start_gate = {"gate_reason_before": gate.get("reason"), **result}
        logging.getLogger(__name__).info("run-start reconcile: %s", self._run_start_gate)

    def _adopt_run_start_state(self):
        """Derive start-of-run state from ROS, not from a previous client.

        Each TaskRun (plain run or one Dashboard TaskRun) builds a fresh
        client, so in-memory flags start empty. The previous run may have left
        an object attached in MoveIt, or stopped the arm moments ago. Keep the
        gripper preserved while MoveIt still reports an attachment (or when the
        attachment state cannot be read), and make the first observation wait
        for settled feedback whenever feedback timing is configured.
        """
        try:
            attached = self.motion.scene().robot_state.attached_collision_objects
        except Exception:
            attached = None
        if attached is None or len(attached) > 0:
            self._holding_object = True
        delay, tolerance = self._feedback_timing()
        if delay is not None and tolerance is not None:
            self._motion_done_at = time.monotonic()
            self._needs_settle = True

    def get_task_language(self):
        return self._task_language

    def _status(self):
        execution = self.motion.execution_state()
        return {
            "episode_id": self._episode,
            "take_action_cnt": self._steps,
            "take_action_cnt_known": getattr(self, "_steps_known", True),
            "lifecycle": "CLOSED"
            if self._closed
            else "HOLD"
            if execution["outcome_unknown"]
            else "RUNNING",
            "motion_execution": execution,
            "eval_success": True if self.task_evaluator.outcome == "success" else None,
            "authoritative_outcome": self.task_evaluator.outcome,
            "task_evidence": self.task_evaluator.status(),
            "hardware_mode": self.motion.runtime().get("hardware_mode"),
            "run_start_reconcile": getattr(self, "_run_start_gate", None),
        }

    def _qpos(self):
        joints = self.motion.joints(wait_s=0.5)
        if "gripper" not in joints or not np.isfinite(joints["gripper"]):
            raise RuntimeError("measured_gripper_state_missing")
        width = joints["gripper"] / self.motion.config.gripper_width_m
        # Accept the full stroke; only the D6 model value saturates at 1.0 (0.076 m).
        if not -0.01 <= width <= GRIPPER_STROKE_M / self.motion.config.gripper_width_m + 0.01:
            raise RuntimeError("measured_gripper_out_of_range")
        return np.array(
            [joints[name] for name in ARM_JOINTS] + [float(np.clip(width, 0, 1))]
        )

    def _feedback_timing(self):
        timing = list(self.cameras.config.values())
        delay = (
            None
            if not timing or any(item.get("arm_delay_max_s") is None for item in timing)
            else max(item["arm_delay_max_s"] for item in timing)
        )
        tolerance = (
            None
            if not timing
            or any(item.get("qpos_static_tolerance_rad") is None for item in timing)
            else min(item["qpos_static_tolerance_rad"] for item in timing)
        )
        return delay, tolerance

    def observe(self):
        # The stationary bracket must reach back to the boundary, but the vendor
        # keeps only a few seconds of q_history. Without motion the boundary never
        # moves, so planner think time alone made every later observation fail.
        # Re-prove stillness instead of stretching the proof over a stale boundary.
        if (
            not self._needs_settle
            and self._motion_done_at is not None
            and time.monotonic() - self._motion_done_at > RESETTLE_AFTER_S
            and self.motion.config.expected_hardware_mode != "mock"
        ):
            self._needs_settle = True
        if self._needs_settle:
            delay, tolerance = self._feedback_timing()
            self._motion_done_at = self.motion.wait_stationary(
                self._motion_done_at, delay_max_s=delay, tolerance_rad=tolerance
            )
            self.motion._scene_not_before = self._motion_done_at
            self._needs_settle = False
        boundary = self._motion_done_at
        views = self.cameras.snapshot(not_before_monotonic_s=boundary)
        arm, arm_evidence = self.cameras.capture_joints(views, boundary)
        for view in views.values():
            view["camera_meta"]["motion_epoch"] = self._motion_epoch
        qpos = self._qpos()
        qpos[:7] = [arm[name] for name in ARM_JOINTS]
        capture_ids = [
            views[name]["camera_meta"].get("capture_id") for name in sorted(views)
        ]
        snapshot = (
            hashlib.sha256(f"{self._episode}:{capture_ids}".encode()).hexdigest()
            if all(capture_ids)
            else uuid4().hex
        )
        observation = {
            "snapshot_id": snapshot,
            "frames": {name: view["rgb"] for name, view in views.items()},
            "depths": {name: view["depth"] for name, view in views.items()},
            "state": {"joint_position": qpos},
        }
        observation["policy_frames"] = {
            name: view.get("policy_rgb", view["rgb"]) for name, view in views.items()
        }
        try:
            geometry = importlib.import_module(
                "realstack.perception.nero_loom_geometry"
            )
            observation["loom_artifacts"] = geometry.loom_observation_artifacts(views)
        except ModuleNotFoundError as error:
            if not (error.name or "").startswith("realstack"):
                raise
            observation["camera_meta"] = {
                "cameras": {name: view["camera_meta"] for name, view in views.items()}
            }
        self.last_obs = observation
        self.last_info = {
            "episode_status": self._status(),
            "env_revision": self._steps,
            "robot_state": {
                "motion_backend": "ros2_moveit",
                "runtime": self.motion.runtime(),
                "tcp_pose": self.motion.pose_dict(self.motion.fk(arm)),
                "arm_state_evidence": arm_evidence,
                "motion_epoch": self._motion_epoch,
                "motion_done_monotonic_s": boundary,
                "capture_evidence": {
                    name: {
                        key: view["camera_meta"].get(key)
                        for key in (
                            "rgb_t_capture_monotonic_s",
                            "depth_t_capture_monotonic_s",
                            "capture_uncertainty_s",
                            "not_before_monotonic_s",
                            "motion_epoch",
                        )
                    }
                    for name, view in views.items()
                },
                "gripper_sample_monotonic_s": time.monotonic(),
            },
        }
        return observation, self.last_info

    def read_control_state(self):
        return {"state": {"joint_position": self._qpos()}}, {
            "episode_status": self._status()
        }

    def get_camera_meta(self, camera):
        if not self.last_obs:
            self.observe()
        artifacts = self.last_obs.get("loom_artifacts", {})
        meta = artifacts.get("camera_meta.json", self.last_obs.get("camera_meta", {}))
        return meta.get("cameras", {}).get(camera, {})

    def record_task_evidence(self, evidence):
        """Accept sensor-tool measurements for the deployment-defined task."""
        return self.task_evaluator.update(evidence)

    def capabilities(self, *, refresh=True):
        del refresh
        state = "AVAILABLE"
        try:
            self.motion.joints()
        except RuntimeError:
            state = "UNAVAILABLE"
        if self.motion.execution_state()["outcome_unknown"]:
            state = "UNAVAILABLE"
        if (
            self.motion.runtime().get("hardware_mode") != "mock"
            and not self._cartesian_validated
        ):
            state = "UNAVAILABLE"
        vla = self.motion.vla_readiness()
        if self._policy is None:
            vla = {"state": "UNAVAILABLE", "reason": "policy_not_attached"}
        if not getattr(self, "_steps_known", True):
            vla = {"state": "UNAVAILABLE", "reason": "execution_budget_unknown"}
        if self.motion.config.expected_hardware_mode == "topics" and any(
            value is None for value in self._feedback_timing()
        ):
            vla = {
                "state": "UNAVAILABLE",
                "reason": "observation_feedback_timing_not_measured",
            }
        return {
            "items": {
                "control.cartesian": {
                    "state": state,
                    "health": "HEALTHY",
                    "backend": "moveit",
                },
                "control.recovery": {
                    "state": "AVAILABLE"
                    if self._recovery is not None
                    else "UNAVAILABLE"
                },
                "policy.vla": vla,
            }
        }

    def require_capability(self, capability_id):
        value = self.capabilities()["items"].get(
            capability_id, {"state": "UNAVAILABLE"}
        )
        if value["state"] != "AVAILABLE":
            raise CapabilityUnavailable(capability_id, value)
        return value

    def remaining_steps(self):
        return (
            max(0, self._limit - self._steps)
            if getattr(self, "_steps_known", True)
            else 0
        )

    def retreat_contact(self, delta_tcp):
        """Cleanup uses the stored approach, even after the task budget ends."""
        self.require_capability("control.cartesian")
        opened = self.motion.set_gripper(open=True)
        if not opened.get("ok"):
            return {"ok": False, "stages": [opened]}
        pose = self.motion.pose_dict(self.motion.fk())
        quaternion = pose["quaternion_xyzw"]
        delta = Rotation.from_quat(quaternion).apply(delta_tcp)
        moved = self.motion.move_pose(
            (np.asarray(pose["position"]) + delta).tolist(), quaternion, linear=True
        )
        self._steps += 2
        self._motion_done_at = time.monotonic()
        self._needs_settle = True
        self._motion_epoch += 1
        return {
            "ok": moved.get("ok", False),
            "stages": [opened, moved],
            "cleanup_outside_task_budget": True,
        }

    def extension_call(self, method, *, capability=None, mutation=False, **kwargs):
        if capability:
            self.require_capability(capability)
        if mutation and not getattr(self, "_steps_known", True):
            return {
                "ok": False,
                "state": "FAILED",
                "reason": "execution_budget_unknown",
            }
        if mutation and self._steps >= self._limit:
            return {
                "ok": False,
                "state": "FAILED",
                "reason": "episode_budget_exhausted",
            }
        if method in {"env.move_delta", "env.rotate_delta"}:
            if kwargs.get("frame") != "base":
                raise ValueError("NERO motion tools use the base frame")
            rotate = method == "env.rotate_delta"
            result = self.motion.cartesian_delta(
                kwargs["delta_rpy" if rotate else "delta_xyz"], rotate=rotate
            )
        elif method == "env.move_pose":
            self.require_capability("control.cartesian")
            result = self.motion.move_pose(
                kwargs["position"],
                kwargs["quaternion_xyzw"],
                linear=kwargs.get("linear", False),
            )
        elif method == "env.scene_box":
            result = self.motion._run(
                lambda epoch: {"ok": self.motion.apply_box(**kwargs)},
                check_collision=False,
            )
        elif method == "env.attach_object":
            result = self.motion._run(lambda epoch: self.motion.attach_object(**kwargs))
            if result.get("ok"):
                self._holding_object = True
        elif method == "env.detach_object":
            result = self.motion._run(lambda epoch: self.motion.detach_object(**kwargs))
        elif method == "env.set_gripper":
            result = self.motion.set_gripper(open=kwargs["open"])
            if result.get("ok") and kwargs["open"]:
                self._holding_object = False
        elif method == "env.recover_joint_posture":
            self.require_capability("control.recovery")
            if (
                self.motion.config.expected_hardware_mode == "topics"
                and not self.motion._gate.get("enabled")
            ):
                resumed = self.motion.reconcile_control(
                    preserve_gripper_required=self._holding_object
                )
                if not resumed.get("ok"):
                    return resumed
            result = self.motion.move_joints(self._recovery)
        elif method == "env.reconcile_control":
            return self.motion.reconcile_control(
                preserve_gripper_required=self._holding_object
                or kwargs.get("preserve_gripper_required", False)
            )
        else:
            raise ValueError(f"Unsupported ROS Env extension: {method}")
        if mutation:
            self._steps += 1
            if method in {
                "env.move_delta",
                "env.rotate_delta",
                "env.move_pose",
                "env.set_gripper",
                "env.recover_joint_posture",
            }:
                self._motion_done_at = time.monotonic()
                self._needs_settle = True
                self._motion_epoch += 1
        return result

    def request_stop(self, **kwargs):
        del kwargs
        self._stop_generation += 1
        return self.motion.stop()

    def vla_act(
        self, *, task_text, policy_ref, step_budget, episode_budget_limit, use_length
    ):
        from nero_runtime.ros_vla_pipeline import run_policy_pipeline

        self.require_capability("policy.vla")
        if (
            type(use_length) is not int
            or use_length != self.motion.config.vla_use_length
        ):
            raise ValueError(
                "NERO VLA execution length differs from the configured 8/10-row schedule"
            )
        available = min(
            step_budget, self._limit - self._steps, episode_budget_limit - self._steps
        )
        action_budget = max(0, int(available) // use_length * use_length)
        if not action_budget:
            return {
                "ok": False,
                "executed_actions": 0,
                "reason": "episode_budget_exhausted",
            }
        delay, tolerance = self._feedback_timing()
        return self.motion.run_vla_session(
            lambda session: run_policy_pipeline(
                self,
                session,
                task_text=task_text,
                policy_ref=policy_ref,
                action_budget=action_budget,
            ),
            expected_epoch=self.motion.epoch(),
            delay_max_s=delay,
            tolerance_rad=tolerance,
        )

    def close(self):
        if not self._closed:
            self._closed = True
            self._stop_generation += 1
            try:
                self.cameras.close()
            finally:
                try:
                    self.motion.close()
                finally:
                    if self._policy_worker is not None:
                        self._policy_worker.close()
