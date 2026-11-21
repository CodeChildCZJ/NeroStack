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

"""Extend the pinned vendor node with its public receive callback evidence.

Reuse realstack's RxMonitor and QHistory; all CAN transport, decoding and control
remain in the vendor node. Imports alone never construct a device.
"""

import hashlib
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

SDK_REVISION = "d90e234ba8e408cfa964b38aa9120b3131fc9f85"
SDK_PYTHON_SHA256 = "a02fb642e953be5ca7fd6a253ebae6d4bd610b4a56239b0a93b5d75c5d487f91"
# Read on 2026-11-11; speed was unchanged by the position-limit adjustment.
FIRMWARE_MAX_SPEED_RAD_S = (3.14, 3.14, 3.14, 3.14, 3.92, 3.92, 3.92)
# 8f 2026-11-17: firmware stores position limits in whole degrees (11-11 table -100.5/104.2/
# -43.5/-97.4/98.1 reads back -101/104/-44/-97/98), so a configured table matches within 0.5 deg.
FIRMWARE_LIMIT_ROUNDING_RAD = math.radians(0.5) + 1e-6


def vla_velocity_caps(evidence, joint_limits):
    """Validate the same position table and rad/s evidence on both ROS sides."""
    if (
        not isinstance(evidence, dict)
        or evidence.get("available") is not True
        or evidence.get("source") != "pyAgxArm.get_joint_angle_vel_limits"
        or evidence.get("position_unit") != "rad"
        or evidence.get("velocity_unit") != "rad/s"
        or evidence.get("joint_names") != [f"joint{i}" for i in range(1, 8)]
    ):
        raise ValueError("verified firmware motion evidence is required for VLA")
    percent = evidence.get("speed_percent")
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("invalid firmware speed_percent evidence")
    speeds, bounds = evidence.get("max_speed_rad_s"), evidence.get("position_bounds")
    if (
        not isinstance(speeds, list)
        or not isinstance(bounds, list)
        or not (len(speeds) == len(bounds) == 7)
    ):
        raise ValueError("firmware motion evidence must cover seven joints")
    caps = []
    for index, expected in enumerate(FIRMWARE_MAX_SPEED_RAD_S):
        speed = float(speeds[index])
        pair = bounds[index]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid firmware position evidence")
        lower, upper = map(float, pair)
        configured = joint_limits.get(f"joint{index + 1}", {})
        if (
            not all(math.isfinite(x) for x in (speed, lower, upper))
            or lower >= upper
            or not math.isclose(speed, expected, rel_tol=0.02, abs_tol=0.01)
            or not all(
                math.isclose(
                    configured.get(key, float("nan")),
                    value,
                    abs_tol=FIRMWARE_LIMIT_ROUNDING_RAD,
                )
                for key, value in (("lower", lower), ("upper", upper))
            )
        ):
            raise ValueError("firmware and configured VLA limit tables differ")
        caps.append(speed * percent / 100.0)
    return caps


def read_motion_limits(robot, speed_percent):
    """Query the public SDK; never enable motors, set limits or send motion.

    A changed speed table needs an explicit unit/configuration review. Rejecting
    evidence here disables VLA without replacing a missing read with URDF limits.
    """
    if isinstance(speed_percent, bool) or not isinstance(speed_percent, int):
        raise ValueError("firmware speed_percent must be an integer")
    if not 1 <= speed_percent <= 100:
        raise ValueError("firmware speed_percent must be in [1, 100]")
    speeds, bounds = [], []
    for joint, expected in enumerate(FIRMWARE_MAX_SPEED_RAD_S, 1):
        reply = None
        for _ in range(3):
            reply = robot.get_joint_angle_vel_limits(
                joint, timeout=1.5, min_interval=0.0
            )
            if reply is not None:
                break
        if reply is None:
            raise ValueError(f"firmware limits unavailable for joint{joint}")
        limits = reply.msg
        speed = float(limits.max_joint_spd)
        lower, upper = (
            float(limits.min_angle_limit),
            float(limits.max_angle_limit),
        )
        if not all(math.isfinite(x) for x in (speed, lower, upper)) or lower >= upper:
            raise ValueError(f"invalid firmware limits for joint{joint}")
        if not math.isclose(speed, expected, rel_tol=0.02, abs_tol=0.01):
            raise ValueError(
                f"joint{joint} speed {speed!r} differs from verified rad/s table"
            )
        speeds.append(speed)
        bounds.append([lower, upper])
    return {
        "available": True,
        "source": "pyAgxArm.get_joint_angle_vel_limits",
        "position_unit": "rad",
        "velocity_unit": "rad/s",
        "joint_names": [f"joint{i}" for i in range(1, 8)],
        "position_bounds": bounds,
        "max_speed_rad_s": speeds,
        "speed_percent": speed_percent,
    }


def verify_sdk():
    """Check actual imported source; SDK version 1.0.0 spans several revisions."""
    import pyAgxArm

    root = Path(pyAgxArm.__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    if digest.hexdigest() != SDK_PYTHON_SHA256:
        raise RuntimeError(f"Imported pyAgxArm source differs from {SDK_REVISION}")


def verify_firmware(robot, compact_version):
    """Read the device version; never infer 1.121 from the spelling v121."""
    from pyAgxArm import resolve_firmware_profile

    expected = f"{compact_version[1]}.{compact_version[2:]}"
    actual = robot.get_firmware(timeout=2.0)
    actual = actual.get("software_version") if isinstance(actual, dict) else None
    if actual != expected or resolve_firmware_profile(
        "nero", actual
    ) != resolve_firmware_profile("nero", expected):
        raise RuntimeError(
            f"Configured firmware {expected} differs from device {actual!r}"
        )
    return actual


class FeedbackObserver:
    """Observe the SDK's decoded cache after both vendor decoders run."""

    def __init__(self, robot, *, clock=None):
        from pyAgxArm.protocols.can_protocol.drivers.effector.agx_gripper.default.parser import (
            Codec,
        )
        from realstack.core.clock import MonotonicClock
        from realstack.hw.nero.rx_monitor import RxMonitor
        from realstack.perception.q_history import QHistory

        self.robot = robot
        self.clock = clock or MonotonicClock()
        self.history = QHistory(retention_s=8.0, max_gap_s=0.1)
        self.gripper_history = QHistory(retention_s=8.0, max_gap_s=0.1)
        self.rx = RxMonitor(self.clock)
        self.sequence, self.counts = 0, None
        self.gripper_sequence = 0
        self.stream = uuid4().hex
        self.lock = threading.Lock()
        self.gripper_codec = Codec()
        self.width_mode = False
        if not self.rx.attach(robot):
            raise RuntimeError("Vendor receive monitor could not attach")
        robot.get_context().register_parser_packet_fun(self.decoded_frame)

    def decoded_frame(self, message):
        from realstack.core.types import ArmState, Stamped

        try:
            if int(message.arbitration_id) == 0x2A8:
                decoded = SimpleNamespace()
                self.gripper_codec.decode_2A8_gripper(decoded, message.data)
                self.width_mode = decoded.mode == "width"
                evidence = self.rx.evidence("gripper")
                if self.width_mode and evidence.state == "proven":
                    if (
                        not math.isfinite(decoded.value)
                        or not -0.001 <= decoded.value <= 0.101  # URDF gripper upper 0.1 m + 1 mm
                    ):
                        raise ValueError("gripper width feedback outside range")
                    self.gripper_sequence += 1
                    sample = Stamped(
                        SimpleNamespace(
                            q=[decoded.value],
                            status={"freshness": "proven", "rx": evidence},
                        ),
                        evidence.t_rx,
                        self.clock.now(),
                        self.gripper_sequence,
                    )
                    with self.lock:
                        self.gripper_history.feed(sample)
                else:
                    with self.lock:
                        self.gripper_history.feed(
                            Stamped(
                                SimpleNamespace(
                                    q=[0.0],
                                    status={"freshness": "held:gripper_not_width"},
                                ),
                                self.clock.now(),
                                self.clock.now(),
                                self.gripper_sequence,
                            )
                        )
                return
            if int(message.arbitration_id) not in (0x2A5, 0x2A6, 0x2A7, 0x2A9):
                return
            evidence = self.rx.evidence("joint")
            if evidence.state != "proven":
                return
            counts = evidence.counts
            if self.counts is not None and not all(
                a > b for a, b in zip(counts, self.counts)
            ):
                return
            angles = self.robot.get_joint_angles()
            if angles is None:
                return
            self.counts = counts
            self.sequence += 1
            sample = Stamped(
                ArmState(angles.msg, None, {"freshness": "proven", "rx": evidence}),
                evidence.t_rx,
                self.clock.now(),
                self.sequence,
            )
            with self.lock:
                self.history.feed(sample)
        except Exception:
            # An exception escaping a public parser callback stops vendor CAN.
            self.rx.deactivate()

    def snapshot(self):
        from realstack.core.types import ArmState, Stamped

        now = self.clock.now()
        joint, gripper = self.rx.evidence("joint"), self.rx.evidence("gripper")
        fresh = self.width_mode and all(
            ev.state == "proven" and 0 <= now - ev.t_rx <= 0.25
            for ev in (joint, gripper)
        )
        with self.lock:
            if not fresh:
                self.history.feed(
                    Stamped(
                        ArmState([0] * 7, None, {"freshness": "held:receive_gap"}),
                        now,
                        now,
                        self.sequence,
                    )
                )
                self.gripper_history.feed(
                    Stamped(
                        SimpleNamespace(
                            q=[0.0], status={"freshness": "held:receive_gap"}
                        ),
                        now,
                        now,
                        self.gripper_sequence,
                    )
                )
            intervals = [interval.as_dict() for interval in self.history.intervals()]
            gripper_intervals = [
                interval.as_dict() for interval in self.gripper_history.intervals()
            ]
        return {
            "sdk_revision": SDK_REVISION,
            "stream_id": self.stream,
            "host_monotonic_s": now,
            "joint_t_rx": joint.t_rx,
            "gripper_t_rx": gripper.t_rx,
            "all_groups_fresh": fresh,
            "q_history": intervals,
            "gripper_history": gripper_intervals,
        }

    def close(self):
        self.rx.deactivate()


def enable_virtual_can_loopback():
    """Let other local sockets see the SDK's TX on a virtual SocketCAN interface."""
    # The SDK opens one socket with local_loopback=False. On a real adapter the frame
    # still reaches the wire; on a vcan (Windows agx_cando CAN bridge) it would vanish.
    # receive_own_messages stays False, so the SDK never reads its own frames back.
    import os

    import can

    original = can.interface.Bus

    def bus(*args, **kwargs):
        channel = kwargs.get("channel", args[0] if args else None)
        net = f"/sys/class/net/{channel}"
        if (kwargs.get("interface") or "socketcan") == "socketcan" and os.path.isdir(
            net
        ) and not os.path.exists(f"{net}/device"):
            kwargs["local_loopback"] = True
        return original(*args, **kwargs)

    can.interface.Bus = bus


def main():
    import rclpy
    enable_virtual_can_loopback()
    from agx_arm_ctrl.agx_arm_ctrl_single_node import AgxArmRosNode
    from std_msgs.msg import String

    verify_sdk()

    class ObservedVendorNode(AgxArmRosNode):
        def __init__(self):
            super().__init__()
            self._evidence_pub = self.create_publisher(
                String, "/nero/feedback_evidence", 1
            )
            self.create_timer(0.05, self._publish_evidence)

        def _load_parameters(self):
            super()._load_parameters()
            if (
                self.arm_type != "nero"
                or not self.fw_version
                or self.auto_enable
                or self.control_enabled
                or self.fast_mode
            ):
                raise ValueError(
                    "Require NERO, explicit firmware, and disabled auto/control/fast mode"
                )

        def _init_agx_arm(self):
            super()._init_agx_arm()
            try:
                self.verified_firmware = verify_firmware(self.agx_arm, self.fw_version)
            except Exception:
                self.agx_arm.disconnect()
                raise
            try:
                self.firmware_motion_limits = read_motion_limits(
                    self.agx_arm, self.get_parameter("speed_percent").value
                )
            except Exception as error:
                self.firmware_motion_limits = {
                    "available": False,
                    "reason": f"firmware_motion_limits_unavailable: {error}",
                }
                self.get_logger().warning(self.firmware_motion_limits["reason"])

        def _init_effector(self):
            super()._init_effector()
            # Both arm and gripper decoders must precede these public callbacks.
            self._observer = FeedbackObserver(self.agx_arm)

        def _publish_evidence(self):
            evidence = self._observer.snapshot()
            evidence["verified_firmware"] = self.verified_firmware
            evidence["firmware_motion_limits"] = self.firmware_motion_limits
            self._evidence_pub.publish(String(data=json.dumps(evidence)))

    rclpy.init()
    node = ObservedVendorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._observer.close()
        if rclpy.ok():
            rclpy.shutdown()
        if node.publisher_thread.is_alive():
            node.publisher_thread.join(timeout=2.0)
        node.agx_arm.disconnect()
        node.destroy_node()
