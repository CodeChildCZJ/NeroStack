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

"""Run the physical gate path against ROS services and SDK callback fixtures."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from perception_smoke import stop
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import SetBool

from nero_runtime.ros_motion import RosMotionClient, RosMotionConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    log = (args.output / "launch.log").open("w")
    report = {
        "physical_robot_tested": False,
        "vendor_required": True,
        "synthetic_sdk_callbacks": True,
        "checks": {},
    }
    processes, motion = [], None

    def launch(command):
        value = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        processes.append(value)

    def wait(predicate, reason, timeout=15):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise RuntimeError(f"{reason}: {motion._gate}")
            time.sleep(0.02)

    def check(name):
        report["checks"][name] = {"passed": True, "gate": dict(motion._gate)}

    try:
        launch([sys.executable, str(root / "topic_fixture.py"), "--vendor"])
        launch([
            "ros2",
            "launch",
            "nero_loom",
            "bringup.launch.py",
            "hardware:=topics",
            "vendor_required:=true",
            f"joint_limits_file:={root / 'joint_limits.nero.yaml'}",
        ])
        motion = RosMotionClient(RosMotionConfig(expected_hardware_mode="topics"))
        options = motion.node.create_publisher(String, "/nero/test_fixture/options", 1)
        arm = motion._gate_arm
        assert arm.wait_for_service(timeout_sec=40)
        wait(
            lambda: options.get_subscription_count() > 0 and bool(motion._gate),
            "Fixture not discovered",
        )
        time.sleep(0.7)
        assert not motion._wait(arm.call_async(SetBool.Request(data=True)), 3).success
        check("missing_gripper_cannot_arm")

        def configure(**kwargs):
            options.publish(String(data=json.dumps(kwargs)))
            time.sleep(0.15)

        def open_gate():
            wait(lambda: motion._gate.get("can_arm"), "Feedback never realigned", 35)
            response = motion._wait(arm.call_async(SetBool.Request(data=True)), 3)
            assert response.success, response.message
            wait(lambda: motion._gate.get("enabled"), "Enable not acknowledged")

        configure(omit_gripper=False)
        motion.wait_ready(60)
        import numpy as np

        safe_home = np.radians([0.879, -100.485, 2.006, 125.909, 0.430, -4.166, 95.913])
        limits = motion.runtime()["joint_limits"]
        assert all(
            limits[f"joint{i}"]["lower"] <= q <= limits[f"joint{i}"]["upper"]
            for i, q in enumerate(safe_home, 1)
        )
        pose = motion.pose_dict(
            motion.fk({f"joint{i}": q for i, q in enumerate(safe_home, 1)})
        )
        assert np.isfinite(pose["position"]).all()
        check("firmware_limits_include_safe_home_and_fk")
        open_gate()
        assert abs(motion.joints()["joint1"] - 0.15) < 0.001
        check("nonzero_startup_aligned")
        result = motion.move_joints([0.16, 0.2, 0, -0.4, 0, 0.2, 0])
        assert result["ok"] and result["measured_endpoint_verified"], result
        check("raw_endpoint_verified")
        configure(gripper_stop_width_m=0.025)
        assert motion.set_gripper(open=True)["ok"]
        closed = motion.set_gripper(open=False)
        assert closed["ok"] and abs(motion.joints()["gripper"] - 0.025) < 0.001, closed
        time.sleep(0.5)
        assert abs(motion.joints()["gripper"] - 0.025) < 0.001
        check("force_limited_close_not_zero_position_failure")
        commands = []
        subscription = motion.node.create_subscription(
            JointState,
            "/control/joint_states",
            lambda message: commands.append(dict(zip(message.name, message.position))),
            10,
        )
        assert motion.stop()["ok"]
        time.sleep(0.6)
        wait(
            lambda: motion._gate.get("gripper_alignment") == "contact_hold",
            "Held gripper lost the forwarded target",
        )
        resumed = motion.reconcile_control(preserve_gripper_required=True)
        assert resumed["ok"] and resumed["gripper_force_reference_preserved"], resumed
        time.sleep(0.4)
        assert commands and all(
            abs(command["gripper"]) < 1e-6 for command in commands
        ), commands
        motion.node.destroy_subscription(subscription)
        check("stop_reconcile_preserves_contact_force_reference")
        configure(gripper_stop_width_m=None)
        for field, value, reset in (
            ("freeze_group", 0x2A5, None),
            ("repeat_stamp", True, False),
            ("motors_enabled", False, True),
        ):
            configure(**{field: value})
            wait(
                lambda: (
                    not motion._gate.get("enabled")
                    and motion._gate.get("vendor_closed")
                ),
                f"Gate did not close: {field}",
            )
            check(f"{field}_closes_gate")
            configure(**{field: reset})
            wait(lambda: motion._gate.get("can_arm"), f"Cannot realign after {field}")
            assert not motion._gate["enabled"]
            open_gate()
        check("recovered_feedback_does_not_auto_arm")
        result = motion.stop()
        assert result["ok"] and motion._gate["vendor_closed"], result
        check("stop_acknowledged")
        time.sleep(0.6)
        resumed = motion.reconcile_control()
        assert resumed["ok"] and motion._gate["enabled"], resumed
        check("confirmed_stop_realigns_without_enabling_motors")
        assert motion.stop()["ok"]
        configure(open_delay_s=1.5)
        wait(lambda: motion._gate.get("can_arm"), "Cannot align for delayed response")
        assert motion._wait(arm.call_async(SetBool.Request(data=True)), 3).success
        time.sleep(0.1)
        assert motion._wait(arm.call_async(SetBool.Request(data=False)), 3).success
        wait(
            lambda: (
                not motion._gate.get("vendor_open_pending")
                and motion._gate.get("vendor_closed")
            ),
            "Late enable escaped close",
        )
        assert not motion._gate["enabled"]
        check("late_vendor_enable_is_closed_again")
        configure(open_delay_s=0.0)
        open_gate()
        configure(close_delay_s=2.5)
        result = motion.stop()
        assert not result["ok"] and motion.execution_state()["outcome_unknown"], result
        check("missing_close_ack_is_not_success")
        wait(
            lambda: motion._gate.get("vendor_closed"), "Delayed close did not complete"
        )
        report["passed"] = True
    finally:
        if motion is not None:
            motion.close()
        for process in reversed(processes):
            stop(process)
        log.close()
        report["process_exit_codes"] = [process.returncode for process in processes]
        report["child_process_failure"] = (
            "process has died" in (args.output / "launch.log").read_text()
        )
        if report["child_process_failure"] or any(
            code != 0 for code in report["process_exit_codes"]
        ):
            report["passed"] = False
        (args.output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
