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

"""Publish runtime provenance and optional, explicitly recorded RGB fixtures."""

import json

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String


class RuntimeNode(Node):
    def __init__(self):
        super().__init__("nero_runtime")
        mode = self.declare_parameter("hardware_mode", "mock").value
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._provenance = self.create_publisher(String, "/nero/runtime", qos)
        self._metadata = {"hardware_mode": mode, "physical_execution_verified": False}
        self._metadata["joint_limits"] = json.loads(
            self.declare_parameter("joint_limits_json", "{}").value
        )
        self._metadata["joint_limits_source"] = self.declare_parameter(
            "joint_limits_source", "urdf"
        ).value
        self._metadata["joint_limits_sha256"] = self.declare_parameter(
            "joint_limits_sha256", ""
        ).value
        self._metadata["flange_source"] = json.loads(
            self.declare_parameter("flange_source_json", "{}").value
        )
        self._metadata["sensors_config_sha256"] = self.declare_parameter(
            "sensors_config_sha256", ""
        ).value
        self._images = []
        for camera, parameter in (
            ("cam_high", "replay_high"),
            ("cam_wrist", "replay_wrist"),
        ):
            path = self.declare_parameter(parameter, "").value
            if not path:
                continue
            if mode != "mock":
                raise ValueError("Recorded RGB replay is restricted to mock hardware")
            import numpy as np
            from cv_bridge import CvBridge
            from PIL import Image as PILImage

            frame = np.asarray(PILImage.open(path).convert("RGB"))
            message = CvBridge().cv2_to_imgmsg(frame, encoding="rgb8")
            message.header.frame_id = f"{camera}_optical_frame"
            publisher = self.create_publisher(Image, f"/nero/{camera}/image_raw", 2)
            self._images.append((publisher, message))
        self._metadata["rgb_source"] = (
            "recorded_replay" if self._images else "external_topics"
        )
        self._metadata["calibration_validated"] = False
        self.create_timer(0.2, self._publish)

    def _publish(self):
        self._provenance.publish(String(data=json.dumps(self._metadata)))
        for publisher, message in self._images:
            message.header.stamp = self.get_clock().now().to_msg()
            publisher.publish(message)


def main():
    rclpy.init()
    node = RuntimeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
