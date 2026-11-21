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

"""Publish explicit factory optical TF and checked hand-eye artifacts."""

import hashlib
import json
from pathlib import Path


def load_factory(settings, camera):
    import numpy as np
    from scipy.spatial.transform import Rotation

    path = Path(settings["depth_to_color_file"])
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != settings["depth_to_color_sha256"]
    ):
        raise ValueError("Factory depth-to-color hash does not match")
    value = json.loads(path.read_text())
    if (
        value["parent_frame"] != f"{camera}_color_optical_frame"
        or value["child_frame"] != f"{camera}_depth_optical_frame"
    ):
        raise ValueError("Factory optical frame names differ from the driver")
    matrix = np.asarray(value["matrix"], float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("Invalid factory transform")
    if not np.allclose(matrix[:3, 3], value["translation_m"]) or not np.allclose(
        matrix[:3, :3],
        Rotation.from_quat(value["quaternion_xyzw"]).as_matrix(),
        atol=1e-5,
    ):
        raise ValueError("Factory matrix and quaternion/translation disagree")
    return value["parent_frame"], value["child_frame"], matrix


def main():
    import numpy as np
    import rclpy
    import yaml
    from geometry_msgs.msg import TransformStamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from scipy.spatial.transform import Rotation
    from std_msgs.msg import String
    from tf2_ros import StaticTransformBroadcaster

    from nero_runtime.calibration import checked_transform

    class CameraTF(Node):
        def __init__(self):
            super().__init__("nero_camera_tf")
            self.config = yaml.safe_load(
                Path(self.declare_parameter("config", "").value).read_text()
            )["cameras"]
            self.broadcaster = StaticTransformBroadcaster(self)
            self.factory = [
                load_factory(settings, name) for name, settings in self.config.items()
            ]
            self.handeye, self.source = [], None
            self.model_changed = False
            self.status = self.create_publisher(
                String,
                "/nero/camera_calibration/state",
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            self.create_subscription(
                String,
                "/nero/runtime",
                self.runtime,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
            )
            self.publish()
            self.create_timer(1.0, self.refresh)

        def runtime(self, message):
            source = json.loads(message.data).get("flange_source")
            if self.source is not None and source != self.source:
                self.model_changed = True
            self.source = source
            self.refresh()

        def refresh(self):
            transforms = []
            state = {}
            for name, settings in self.config.items():
                try:
                    if self.model_changed:
                        raise ValueError(
                            "Robot model changed; restart the complete scene stack"
                        )
                    matrix, label = checked_transform(
                        settings, name, self.source, np.eye(4)
                    )
                    parent = "nero_base" if name == "cam_high" else "flange_link"
                    transforms.append((parent, f"{name}_color_optical_frame", matrix))
                    state[name] = {
                        "ok": True,
                        "source": label,
                        "flange_source": self.source,
                    }
                except (ValueError, OSError, RuntimeError, KeyError) as error:
                    state[name] = {"ok": False, "reason": str(error)}
            self.handeye = transforms
            self.status.publish(String(data=json.dumps(state)))
            self.publish()

        def publish(self):
            messages = []
            for parent, child, matrix in [*self.factory, *self.handeye]:
                message = TransformStamped()
                message.header.stamp = self.get_clock().now().to_msg()
                message.header.frame_id, message.child_frame_id = parent, child
                (
                    message.transform.translation.x,
                    message.transform.translation.y,
                    message.transform.translation.z,
                ) = matrix[:3, 3].tolist()
                q = Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()
                (
                    message.transform.rotation.x,
                    message.transform.rotation.y,
                    message.transform.rotation.z,
                    message.transform.rotation.w,
                ) = q
                messages.append(message)
            self.broadcaster.sendTransform(messages)

    rclpy.init()
    node = CameraTF()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
