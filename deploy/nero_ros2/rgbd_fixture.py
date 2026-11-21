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

"""Known synthetic RGB-D and TF values for offline projection verification."""

import argparse
import json
import signal
from copy import deepcopy
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from tf2_ros import StaticTransformBroadcaster


class RGBDFixture(Node):
    def __init__(self, *, raw=False):
        super().__init__("nero_synthetic_rgbd_fixture")
        self.streams = []
        self.broadcaster = StaticTransformBroadcaster(self)
        transforms = []
        bridge = CvBridge()
        for name in ("cam_high", "cam_wrist"):
            frame = f"{name}_optical_frame"
            info = CameraInfo(width=640, height=480)
            info.header.frame_id = frame
            info.distortion_model = "plumb_bob"
            info.d = [0.0] * 5
            info.r = np.eye(3).reshape(-1).tolist()
            info.k = [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]
            info.p = [
                500.0,
                0.0,
                320.0,
                0.0,
                0.0,
                500.0,
                240.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            ]
            rgb = bridge.cv2_to_imgmsg(
                np.full((480, 640, 3), 100, np.uint8), encoding="rgb8"
            )
            depth = bridge.cv2_to_imgmsg(
                np.ones((480, 640), np.float32), encoding="32FC1"
            )
            inputs = [
                ("image_raw", rgb),
                ("depth_registered", depth),
                ("camera_info", info),
            ]
            prefix = f"/nero/{name}"
            if raw:
                prefix = "/camera_high" if name == "cam_high" else "/camera_wrist"
                info.d = [0.03, -0.005, 0.0, 0.0, 0.0]
                depth_info = deepcopy(info)
                depth_info.d = [0.0] * 5
                depth_info.header.frame_id = f"{name}_depth_optical_frame"
                depth.header.frame_id = depth_info.header.frame_id
                rgb.header.frame_id = frame
                inputs = [
                    ("color/image_raw", rgb),
                    ("color/camera_info", info),
                    ("depth/image_raw", depth),
                    ("depth/camera_info", depth_info),
                ]
                extrinsic = TransformStamped()
                extrinsic.header.frame_id = frame
                extrinsic.child_frame_id = depth_info.header.frame_id
                extrinsic.transform.rotation.w = 1.0
                extrinsic.transform.translation.x = 0.02
                transforms.append(extrinsic)
            for suffix, message in inputs:
                if not raw:
                    message.header.frame_id = frame
                publisher = self.create_publisher(
                    type(message), f"{prefix}/{suffix}", 2
                )
                self.streams.append((publisher, message))
            tf = TransformStamped()
            tf.header.frame_id = "nero_base"
            tf.child_frame_id = frame
            tf.transform.rotation.w = 1.0
            tf.transform.translation.x = 0.1
            transforms.append(tf)
        self.broadcaster.sendTransform(transforms)
        self.create_timer(0.2, self.publish)

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        for publisher, message in self.streams:
            message.header.stamp = stamp
            publisher.publish(message)


class HistoricalRawFixture(RGBDFixture):
    """Replay the immutable 8f DCW pack, with current replay transport stamps."""

    def __init__(self, pack):
        import yaml
        from PIL import Image

        Node.__init__(self, "nero_historical_raw_fixture")
        self.streams = []
        self.broadcaster = StaticTransformBroadcaster(self)
        bridge = CvBridge()
        transforms = []
        for camera, prefix in (
            ("cam_high", "/camera_high"),
            ("cam_wrist", "/camera_wrist"),
        ):
            directory = Path(pack) / camera
            extrinsic = json.loads((directory / "tf_depth_to_color.json").read_text())
            tf = TransformStamped()
            tf.header.frame_id, tf.child_frame_id = (
                extrinsic["parent_frame"],
                extrinsic["child_frame"],
            )
            (
                tf.transform.translation.x,
                tf.transform.translation.y,
                tf.transform.translation.z,
            ) = extrinsic["translation_m"]
            (
                tf.transform.rotation.x,
                tf.transform.rotation.y,
                tf.transform.rotation.z,
                tf.transform.rotation.w,
            ) = extrinsic["quaternion_xyzw"]
            transforms.append(tf)
            for kind, file, encoding, frame in (
                ("color", "input_color_rgb.png", "rgb8", extrinsic["parent_frame"]),
                ("depth", "input_depth_raw_mm.png", "16UC1", extrinsic["child_frame"]),
            ):
                raw = yaml.safe_load(
                    (directory / f"camera_info_{kind}_640x480.yaml").read_text()
                )
                info = CameraInfo(width=raw["image_width"], height=raw["image_height"])
                info.header.frame_id, info.distortion_model = (
                    frame,
                    raw["distortion_model"],
                )
                for attr, key in (
                    ("k", "camera_matrix"),
                    ("d", "distortion_coefficients"),
                    ("r", "rectification_matrix"),
                    ("p", "projection_matrix"),
                ):
                    setattr(info, attr, [float(x) for x in raw[key]["data"]])
                array = np.asarray(Image.open(directory / file))
                image = bridge.cv2_to_imgmsg(
                    array.astype(np.uint16 if kind == "depth" else np.uint8),
                    encoding=encoding,
                )
                image.header.frame_id = frame
                for suffix, message in (("image_raw", image), ("camera_info", info)):
                    publisher = self.create_publisher(
                        type(message), f"{prefix}/{kind}/{suffix}", 5
                    )
                    self.streams.append((publisher, message))
        self.broadcaster.sendTransform(transforms)
        self.create_timer(0.3, self.publish)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--raw-pack", type=Path)
    args = parser.parse_args()
    rclpy.init()
    node = (
        HistoricalRawFixture(args.raw_pack)
        if args.raw_pack
        else RGBDFixture(raw=args.raw)
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
