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

"""Synthetic command echo for testing the standard topic hardware plugin only."""

import argparse
import json
import signal
import time
from types import SimpleNamespace

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool


class TopicFixture(Node):
    def __init__(self, *, vendor=False):
        super().__init__("nero_synthetic_feedback_fixture")
        self.values = dict.fromkeys(
            [*(f"joint{i}" for i in range(1, 8)), "gripper"], 0.0
        )
        self.values.update(
            joint1=0.15, joint2=0.2, joint4=-0.4, joint6=0.2, gripper=0.04
        )
        self.paused = False
        self.vendor = vendor
        self.control_enabled = not vendor
        self.options = {
            "omit_gripper": vendor,
            "freeze_group": None,
            "repeat_stamp": False,
            "motors_enabled": True,
            "open_delay_s": 0.0,
            "close_delay_s": 0.0,
            "gripper_stop_width_m": None,
        }
        self._stamp = None
        self.publisher = self.create_publisher(JointState, "/feedback/joint_states", 10)
        self.create_subscription(JointState, "/control/joint_states", self.command, 10)
        self.create_subscription(Bool, "/nero/test_fixture/pause", self.pause, 1)
        self.create_subscription(
            String, "/nero/test_fixture/options", self.configure, 1
        )
        if vendor:
            from nero_loom.vendor_feedback import FeedbackObserver

            self.callbacks = []
            robot = SimpleNamespace(
                get_context=lambda: SimpleNamespace(
                    register_parser_packet_fun=self.callbacks.append
                ),
                get_joint_angles=lambda: SimpleNamespace(
                    msg=[self.values[f"joint{i}"] for i in range(1, 8)]
                ),
            )
            self.observer = FeedbackObserver(robot)
            self.evidence_pub = self.create_publisher(
                String, "/nero/feedback_evidence", 1
            )
            self.motor_pub = self.create_publisher(
                DiagnosticArray, "/feedback/motor_status", 10
            )
            self.control_events = self.create_publisher(
                String, "/nero/test_fixture/vendor_events", 10
            )
            self.create_service(
                SetBool,
                "/control_enable",
                self.control,
                callback_group=ReentrantCallbackGroup(),
            )
        self.create_timer(0.01, self.publish)

    def command(self, message):
        if self.control_enabled:
            self.values.update(zip(message.name, message.position))
            if self.options["gripper_stop_width_m"] is not None:
                self.values["gripper"] = max(
                    self.values["gripper"], self.options["gripper_stop_width_m"]
                )

    def configure(self, message):
        self.options.update(json.loads(message.data))

    def control(self, request, response):
        time.sleep(self.options["open_delay_s" if request.data else "close_delay_s"])
        self.control_enabled = request.data
        response.success = True
        self.control_events.publish(
            String(data=json.dumps({"enabled": request.data, "time": time.monotonic()}))
        )
        return response

    def pause(self, message):
        self.paused = message.data

    def publish(self):
        if self.paused:
            return
        values = dict(self.values)
        if self.options["omit_gripper"]:
            values.pop("gripper")
        else:
            values["gripper_joint1"] = values["gripper"] / 2
            values["gripper_joint2"] = -values["gripper"] / 2
        message = JointState()
        if self._stamp is None or not self.options["repeat_stamp"]:
            self._stamp = self.get_clock().now().to_msg()
        message.header.stamp = self._stamp
        message.name = list(values)
        message.position = list(values.values())
        message.velocity = [0.0] * len(values)
        self.publisher.publish(message)
        if self.vendor:
            for aid in (0x2A5, 0x2A6, 0x2A7, 0x2A9, 0x2A8):
                if aid == self.options["freeze_group"] or (
                    aid == 0x2A8 and self.options["omit_gripper"]
                ):
                    continue
                for callback in self.callbacks:
                    callback(SimpleNamespace(arbitration_id=aid, data=bytearray(8)))
            self.evidence_pub.publish(String(data=json.dumps(self.observer.snapshot())))
            status = DiagnosticArray()
            status.header.stamp = self.get_clock().now().to_msg()
            status.status = [
                DiagnosticStatus(
                    name=f"joint{i}",
                    level=DiagnosticStatus.OK,
                    values=[
                        KeyValue(
                            key="enabled",
                            value=str(self.options["motors_enabled"]).lower(),
                        )
                    ],
                )
                for i in range(1, 8)
            ]
            self.motor_pub.publish(status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vendor", action="store_true")
    args = parser.parse_args()
    rclpy.init()
    node = TopicFixture(vendor=args.vendor)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
