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

"""Multiply a rectified depth image by a measured per-camera scale (site provisional correction).

The DaBai DCW ROS depth reads ~6-7% long against the calibrated table plane on this site (2026-11-17).
Header, size and invalid (0 / NaN) pixels are preserved; only the depth values change.
"""

import array

import numpy as np

SUPPORTED = {"16UC1": np.uint16, "mono16": np.uint16, "32FC1": np.float32}


def scale_depth(data: bytes, encoding: str, scale: float) -> bytes:
    if not (np.isfinite(scale) and 0.5 <= scale <= 1.5):
        raise ValueError("depth scale must be finite and within [0.5, 1.5]")
    dtype = SUPPORTED.get(encoding)
    if dtype is None:
        raise ValueError(f"unsupported depth encoding {encoding!r}")
    depth = np.frombuffer(data, dtype=dtype)
    if dtype is np.uint16:
        # 16.16 fixed point with rounding: cheap enough for 640x480 @ 15 Hz on the laptop.
        factor = np.uint32(round(scale * 65536))
        out = (depth.astype(np.uint32) * factor + np.uint32(32768)) >> np.uint32(16)
        return np.minimum(out, 65535).astype(np.uint16).tobytes()
    return (depth * np.float32(scale)).astype(np.float32).tobytes()


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = Node("depth_scale")
    scale = float(node.declare_parameter("scale", 1.0).value)
    scale_depth(b"", "16UC1", scale)  # validate once at startup
    publisher = node.create_publisher(Image, "depth_out", 10)

    def relay(message):
        out = Image()
        out.header, out.height, out.width = message.header, message.height, message.width
        out.encoding, out.is_bigendian, out.step = message.encoding, message.is_bigendian, message.step
        # array('B') is stored as-is by the rclpy setter (bytes/list would be copied element-wise).
        out.data = array.array("B", scale_depth(message.data, message.encoding, scale))
        publisher.publish(out)

    node.create_subscription(Image, "depth_in", relay, qos_profile_sensor_data)
    node.get_logger().info(f"depth scale {scale}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
