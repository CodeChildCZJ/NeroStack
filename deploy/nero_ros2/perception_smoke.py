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

"""Run standard RGB-D processing and rosbag replay with synthetic raw inputs."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2


def stop(process):
    if process is not None and process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-pack", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    rclpy.init()
    node = rclpy.create_node("nero_perception_acceptance")
    received = {}
    subscriptions = []
    for camera in ("cam_high", "cam_wrist"):
        for suffix, message_type in (
            ("image_raw", Image),
            ("depth_registered", Image),
            ("camera_info", CameraInfo),
            ("points", PointCloud2),
        ):
            key = f"{camera}/{suffix}"
            subscriptions.append(
                node.create_subscription(
                    message_type,
                    f"/nero/{key}",
                    lambda msg, k=key: received.__setitem__(k, msg),
                    qos_profile_sensor_data,
                )
            )
    log = (args.output / "processing.log").open("w")
    processes = []
    report = {"synthetic_raw_rgbd": True, "physical_robot_tested": False}
    if args.raw_pack:
        report.update(
            synthetic_raw_rgbd=False,
            historical_raw_replay=True,
            calibration_quality="measured_unverified",
        )

    def launch(command):
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        processes.append(process)
        return process

    def wait_frames(seconds=40):
        deadline = time.monotonic() + seconds
        while len(received) < 8 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if len(received) != 8:
            report["missing_outputs"] = sorted(
                {
                    f"{camera}/{suffix}"
                    for camera in ("cam_high", "cam_wrist")
                    for suffix in (
                        "image_raw",
                        "depth_registered",
                        "camera_info",
                        "points",
                    )
                }
                - received.keys()
            )
            raise RuntimeError(f"Missing standard pipeline outputs: {sorted(received)}")

    def wait_processing():
        expected = {
            f"{camera}_{suffix}"
            for camera in ("cam_high", "cam_wrist")
            for suffix in (
                "color_rectify",
                "depth_rectify",
                "register",
                "pointcloud",
                "rectified_info",
            )
        }
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if expected <= set(node.get_node_names()) and all(
                node.count_subscribers(f"/{raw}/{stream}") >= 1
                for raw in ("camera_high", "camera_wrist")
                for stream in (
                    "color/image_raw",
                    "color/camera_info",
                    "depth/image_raw",
                    "depth/camera_info",
                )
            ):
                return
        raise RuntimeError("Standard processing graph did not become ready")

    try:
        processing = launch([
            "ros2",
            "launch",
            "nero_loom",
            "perception.launch.py",
            f"config:={root / 'perception.example.yaml'}",
        ])
        fixture = launch([
            sys.executable,
            str(root / "rgbd_fixture.py"),
            "--raw",
            *(["--raw-pack", str(args.raw_pack)] if args.raw_pack else []),
        ])
        wait_frames()
        bridge = CvBridge()
        from realstack.hw.cameras.depth_register import register_depth_to_color

        per_camera = {}
        for camera in ("cam_high", "cam_wrist"):
            depth = bridge.imgmsg_to_cv2(received[f"{camera}/depth_registered"])
            info = received[f"{camera}/camera_info"]
            cloud = received[f"{camera}/points"]
            assert not any(info.d)
            assert np.allclose(
                np.asarray(info.k).reshape(3, 3),
                np.asarray(info.p).reshape(3, 4)[:, :3],
            )
            assert depth.shape == (480, 640) and cloud.width * cloud.height == 480 * 640
            if args.raw_pack:
                from PIL import Image as PILImage

                reference = np.asarray(
                    PILImage.open(
                        args.raw_pack / camera / "ref_depth_registered_rect_mm.png"
                    )
                )
                depth_mm = depth.astype(np.float64) * (
                    1000 if depth.dtype.kind == "f" else 1
                )
                valid, old_valid = np.isfinite(depth_mm) & (depth_mm > 0), reference > 0
                both = valid & old_valid
                delta = np.abs(depth_mm[both] - reference[both])
                assert (
                    both.any()
                    and np.median(delta) <= 2
                    and np.percentile(delta, 90) <= 10
                )
                actual_rgb = bridge.imgmsg_to_cv2(
                    received[f"{camera}/image_raw"], desired_encoding="rgb8"
                )
                ref_rgb = np.asarray(
                    PILImage.open(args.raw_pack / camera / "ref_rgb_rect.png")
                )
                rgb_error = np.abs(actual_rgb.astype(float) - ref_rgb)
                per_camera[camera] = {
                    "valid_pixels": int(valid.sum()),
                    "reference_valid_pixels": int(old_valid.sum()),
                    "reference_valid_overlap": float(both.sum() / old_valid.sum()),
                    "depth_delta_mm_median": float(np.median(delta)),
                    "depth_delta_mm_p90": float(np.percentile(delta, 90)),
                    "rgb_delta_mean": float(rgb_error.mean()),
                    "rgb_delta_p99": float(np.percentile(rgb_error, 99)),
                }
                continue
            assert abs(float(depth[240, 320]) - 1.0) < 1e-5
            K = np.asarray(info.k).reshape(3, 3)
            transform = np.eye(4)
            transform[0, 3] = 0.02
            old = (
                register_depth_to_color(
                    np.full((480, 640), 1000, np.uint16), K, K, transform, (640, 480)
                )
                * 0.001
            )
            valid = np.isfinite(depth) & (depth > 0)
            old_valid = old > 0
            both = valid & old_valid
            overlap = np.count_nonzero(both) / np.count_nonzero(valid | old_valid)
            delta = float(np.median(np.abs(depth[both] - old[both])))
            assert overlap > 0.99 and delta < 1e-5
            per_camera[camera] = {
                "valid_pixels": int(valid.sum()),
                "old_new_valid_iou": overlap,
                "old_new_median_depth_delta_m": delta,
                "point_fields": [field.name for field in cloud.fields],
            }
        report["standard_processing"] = per_camera
        bag = args.output / "raw_bag"
        topics = ["/tf", "/tf_static"] + [
            f"/{camera}/{suffix}"
            for camera in ("camera_high", "camera_wrist")
            for suffix in (
                "color/image_raw",
                "color/camera_info",
                "depth/image_raw",
                "depth/camera_info",
            )
        ]
        recorder = launch(["ros2", "bag", "record", "-o", str(bag), *topics])
        until = time.monotonic() + 5
        while time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.1)
        stop(recorder)
        assert recorder.returncode == 0 and (bag / "metadata.yaml").exists()
        stop(fixture)
        stop(processing)
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
        received.clear()
        launch([
            "ros2",
            "launch",
            "nero_loom",
            "perception.launch.py",
            f"config:={root / 'perception.example.yaml'}",
        ])
        wait_processing()
        received.clear()
        player = launch(["ros2", "bag", "play", str(bag), "--delay", "3"])
        wait_frames(20)
        player.wait(15)
        assert player.returncode == 0
        report["rosbag_raw_replay"] = {
            "passed": True,
            "bag": str(bag),
            "output_streams": sorted(received),
        }
        report["passed"] = True
    finally:
        for process in reversed(processes):
            stop(process)
        report["process_exit_codes"] = [process.returncode for process in processes]
        log.flush()
        report["child_process_failure"] = (
            "process has died" in (args.output / "processing.log").read_text()
        )
        if report["child_process_failure"] or any(
            code != 0 for code in report["process_exit_codes"]
        ):
            report["passed"] = False
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        node.destroy_node()
        rclpy.shutdown()
        log.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
