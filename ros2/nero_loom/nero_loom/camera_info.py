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

"""Describe the actual rectified grid using ROS's calibrated camera model."""

from copy import deepcopy

import numpy as np
import rclpy
from image_geometry import PinholeCameraModel
from message_filters import Subscriber, TimeSynchronizer
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, RegionOfInterest


def rectified_info(raw, image):
    """Normalize CameraInfo for an image already produced by image_proc."""
    model = PinholeCameraModel()
    model.fromCameraInfo(raw)
    projection = np.asarray(model.projectionMatrix(), dtype=float)
    if (
        raw.header.frame_id != image.header.frame_id
        or not np.isfinite(projection).all()
        or projection[0, 0] <= 0
        or projection[1, 1] <= 0
        or not np.allclose(projection[:, 3], 0)
        or not np.allclose(model.rotationMatrix(), np.eye(3))
    ):
        raise ValueError("Expected a calibrated monocular RGB-D optical frame")
    expected = (
        model.raw_roi.width // model.binning_x,
        model.raw_roi.height // model.binning_y,
    )
    if (image.width, image.height) != expected:
        raise ValueError("Rectified image dimensions disagree with ROI/binning")
    result = deepcopy(raw)
    result.header = deepcopy(image.header)
    result.width, result.height = image.width, image.height
    result.k = projection[:, :3].reshape(-1).tolist()
    result.p = projection.reshape(-1).tolist()
    result.d = [0.0] * 5
    result.r = np.eye(3).reshape(-1).tolist()
    result.distortion_model = "plumb_bob"
    result.binning_x = result.binning_y = 0
    result.roi = RegionOfInterest()
    return result


class RectifiedInfoNode(Node):
    def __init__(self):
        super().__init__("rectified_camera_info")
        self._publisher = self.create_publisher(CameraInfo, "camera_info_rect", 5)
        self._image = Subscriber(
            self, Image, "image_rect", qos_profile=qos_profile_sensor_data
        )
        self._info = Subscriber(
            self, CameraInfo, "camera_info", qos_profile=qos_profile_sensor_data
        )
        self._sync = TimeSynchronizer([self._info, self._image], 10)
        self._sync.registerCallback(self._receive)

    def _receive(self, info, image):
        try:
            self._publisher.publish(rectified_info(info, image))
        except ValueError as error:
            self.get_logger().error(str(error), throttle_duration_sec=5)


def main():
    rclpy.init()
    node = RectifiedInfoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
