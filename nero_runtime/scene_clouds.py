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

"""Relay standard clouds only with checked capture-time camera transforms."""

import argparse
import hashlib
import json
import threading
import time
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from nero_runtime.ros_env import RosCameraSource
from nero_runtime.ros_motion import RosMotionClient, RosMotionConfig


def table_geometry(settings):
    """Require measured finite bounds before replacing any table voxels."""
    table = settings.get("scene", {}).get("table")
    if table is None:
        return None
    z = settings.get("hybrid", {}).get("table_z")
    bounds = np.asarray(table.get("bounds_xy"), float)
    bottom, band = table.get("bottom_z"), table.get("surface_tolerance_m")
    deviation = table.get("max_plane_deviation_m")
    if (
        table.get("validated") is not True
        or not table.get("measurement_source")
        or z is None
        or bottom is None
        or band is None
        or deviation is None
        or bounds.shape != (2, 2)
        or not np.isfinite(np.r_[bounds.ravel(), z, bottom, band, deviation]).all()
        or np.any(bounds[0] >= bounds[1])
        or bottom >= z
        or band <= 0
        or not 0 <= deviation <= band
    ):
        raise ValueError("measured_table_geometry_required")
    clearance = settings.get("hybrid", {}).get("table_clearance_m", 0.012)
    if clearance < band:
        raise ValueError("table_clearance_below_measured_surface_tolerance")
    return {
        "z": float(z),
        "bounds": bounds,
        "bottom": float(bottom),
        "band": float(band),
    }


def table_rays(points, matrix, table, max_range):
    """Keep camera rays but make measured table returns CLIP in MoveIt."""
    if not np.isfinite(max_range) or max_range <= 0:
        raise ValueError("Invalid PointCloudOctomapUpdater max_range")
    result = np.asarray(points, float).copy()
    world = result @ matrix[:3, :3].T + matrix[:3, 3]
    selected = (
        np.isfinite(result).all(axis=1)
        & (world[:, 2] <= table["z"] + table["band"])
        & (world[:, 2] >= table["bottom"])
        & np.all(world[:, :2] >= table["bounds"][0], axis=1)
        & np.all(world[:, :2] <= table["bounds"][1], axis=1)
    )
    lengths = np.linalg.norm(result, axis=1)
    selected &= (lengths > 0) & (lengths <= max_range)
    result[selected] *= ((max_range + 0.05) / lengths[selected])[:, None]
    return result, int(selected.sum())


def clip_table_cloud(cloud, matrix, table, max_range):
    from sensor_msgs_py import point_cloud2

    output = deepcopy(cloud)
    dtype = point_cloud2.dtype_from_fields(cloud.fields, point_step=cloud.point_step)
    dtype = dtype.newbyteorder(">" if cloud.is_bigendian else "<")
    points = np.ndarray(
        (cloud.height, cloud.width),
        dtype=dtype,
        buffer=output.data,
        strides=(cloud.row_step, cloud.point_step),
    )
    xyz = np.column_stack([points[name].ravel() for name in ("x", "y", "z")])
    clipped, count = table_rays(xyz, matrix, table, max_range)
    for column, name in enumerate(("x", "y", "z")):
        points[name] = clipped[:, column].reshape(cloud.height, cloud.width)
    return output, count


def depth_edge_mask(depth, jump_m, radius=2):
    """Pixels within ``radius`` of a depth jump > ``jump_m`` (DIVERGENCES #407).

    Depth sensors interpolate across silhouettes ("flying pixels"); those mid-air returns
    land outside the padded robot meshes and become octomap obstacles that put the
    robot's own start state in collision.
    """
    if not np.isfinite(jump_m) or jump_m <= 0:
        raise ValueError("scene.edge_jump_m must be positive")
    depth = np.asarray(depth, float)
    valid = np.isfinite(depth) & (depth > 0)
    high = np.where(valid, depth, -np.inf)
    low = np.where(valid, depth, np.inf)
    hi, lo = high.copy(), low.copy()
    rows, cols = depth.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ys = slice(max(dy, 0), rows + min(dy, 0))
            yd = slice(max(-dy, 0), rows + min(-dy, 0))
            xs = slice(max(dx, 0), cols + min(dx, 0))
            xd = slice(max(-dx, 0), cols + min(-dx, 0))
            np.maximum(hi[yd, xd], high[ys, xs], out=hi[yd, xd])
            np.minimum(lo[yd, xd], low[ys, xs], out=lo[yd, xd])
    return valid & (hi - lo > jump_m)


def drop_depth_edges(cloud, jump_m):
    """Set organized-cloud points next to depth discontinuities to NaN (no ray)."""
    from sensor_msgs_py import point_cloud2

    if cloud.height <= 1:
        return cloud, 0
    output = deepcopy(cloud)
    dtype = point_cloud2.dtype_from_fields(cloud.fields, point_step=cloud.point_step)
    dtype = dtype.newbyteorder(">" if cloud.is_bigendian else "<")
    points = np.ndarray(
        (cloud.height, cloud.width),
        dtype=dtype,
        buffer=output.data,
        strides=(cloud.row_step, cloud.point_step),
    )
    mask = depth_edge_mask(points["z"], jump_m)
    for name in ("x", "y", "z"):
        points[name][mask] = np.nan
    return output, int(mask.sum())


def base_column_mask(points, matrix, radius, z_max):
    """Camera-frame points inside the robot base column, a base-frame cylinder (#407).

    The base/shoulder (link1/link2) sits at the corner of the high view, where the
    provisional calibration is worst; its returns survived the self filter and put
    the start state in collision. The column lies outside the manipulation workspace.
    """
    if not (np.isfinite([radius, z_max]).all() and radius > 0):
        raise ValueError("scene.base_column needs finite radius > 0 and z_max")
    points = np.asarray(points, float)
    world = points @ np.asarray(matrix)[:3, :3].T + np.asarray(matrix)[:3, 3]
    return (
        np.isfinite(world).all(axis=1)
        & (np.hypot(world[:, 0], world[:, 1]) < radius)
        & (world[:, 2] < z_max)
    )


def above_workspace_mask(points, matrix, z_max, bounds_xy):
    """Camera-frame points above ``z_max`` inside the base-frame xy box (#411).

    Site assumption: no obstacle above z_max in the manipulation area, so returns
    there are the robot itself (mis-registered at the high-view edge) and would
    otherwise become octomap voxels on the arm's own path.
    """
    bounds = np.asarray(bounds_xy, float)
    if not (
        np.isfinite(z_max)
        and bounds.shape == (2, 2)
        and np.isfinite(bounds).all()
        and np.all(bounds[0] < bounds[1])
    ):
        raise ValueError("scene.drop_above needs finite z_max and bounds_xy")
    points = np.asarray(points, float)
    world = points @ np.asarray(matrix)[:3, :3].T + np.asarray(matrix)[:3, 3]
    return (
        np.isfinite(world).all(axis=1)
        & (world[:, 2] > z_max)
        & np.all(world[:, :2] >= bounds[0], axis=1)
        & np.all(world[:, :2] <= bounds[1], axis=1)
    )


def drop_base_column(cloud, matrix, radius, z_max, above=None):
    from sensor_msgs_py import point_cloud2

    output = deepcopy(cloud)
    dtype = point_cloud2.dtype_from_fields(cloud.fields, point_step=cloud.point_step)
    dtype = dtype.newbyteorder(">" if cloud.is_bigendian else "<")
    points = np.ndarray(
        (cloud.height, cloud.width),
        dtype=dtype,
        buffer=output.data,
        strides=(cloud.row_step, cloud.point_step),
    )
    xyz = np.column_stack([points[name].ravel() for name in ("x", "y", "z")])
    mask = base_column_mask(xyz, matrix, radius, z_max)
    if above is not None:
        mask |= above_workspace_mask(xyz, matrix, above["z_max"], above["bounds_xy"])
    mask = mask.reshape(points.shape)
    for name in ("x", "y", "z"):
        points[name][mask] = np.nan
    return output, int(mask.sum())


class SettleDetector:
    """Report once when the arm comes to rest after moving (DIVERGENCES #410).

    While the arm moves, depth latency makes the MoveIt self filter mask the arm at
    the wrong pose, so arm "ghost" voxels stay in the persistent octomap (mostly
    occluded afterwards, never ray-cleared) and later put the start state in
    collision. The relay clears the octomap once the arm has settled.
    """

    def __init__(self, threshold_rad=0.0012, settle_s=0.6):
        # Still = every joint's range over the last settle_s stays within threshold.
        # A reference-jump detector fired mid-motion during slow (0.05-scaled)
        # trajectory ramps and cleared the scene under an executing action (#414).
        self.threshold, self.settle_s = threshold_rad, settle_s
        self.samples, self.moved = deque(), False

    def update(self, q, now):
        q = np.asarray(q, float)
        if not np.all(np.isfinite(q)):
            return False
        self.samples.append((now, q))
        while self.samples and now - self.samples[0][0] > self.settle_s:
            self.samples.popleft()
        values = np.array([sample for _, sample in self.samples])
        if np.max(values.max(axis=0) - values.min(axis=0)) > self.threshold:
            self.moved = True
            return False
        covered = len(self.samples) >= 2 and now - self.samples[0][0] >= 0.8 * self.settle_s
        if self.moved and covered:
            self.moved = False
            return True
        return False


def capture_cloud(messages, meta):
    """Do not associate a newer cloud with an older checked camera pose."""
    stamp = meta.get("depth_stamp_ros_ns")
    if (
        stamp is None
        or not meta.get("projection_valid")
        or not meta.get("camera_geometry_valid")
    ):
        return None
    frame = meta.get("capture_id", "").split(":", 1)[0]
    return next(
        (
            message
            for message in reversed(messages)
            if message.header.frame_id == frame
            and message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
            == stamp
        ),
        None,
    )


class RawCloud:
    """Serialized PointCloud2 with only its header decoded (DIVERGENCES #405).

    Deserializing every ~10 MB cloud at camera rate cost the laptop ~1.3 cores; only
    the cloud matching a checked capture pose is ever used.
    """

    def __init__(self, raw):
        import struct
        from types import SimpleNamespace

        # CDR: 4-byte encapsulation, int32 sec, uint32 nanosec, uint32 len + frame_id + NUL
        little = raw[1] == 1
        order = "<" if little else ">"
        sec, nanosec, length = struct.unpack_from(order + "iII", raw, 4)
        frame = raw[16 : 16 + length - 1].decode()
        self.raw = raw
        self.header = SimpleNamespace(
            frame_id=frame, stamp=SimpleNamespace(sec=sec, nanosec=nanosec)
        )

    def message(self):
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import PointCloud2

        return deserialize_message(self.raw, PointCloud2)


def main():
    from geometry_msgs.msg import TransformStamped
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sensors-config", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    cameras = settings.get("scene", {}).get("cameras", ["cam_high"])
    # Relay loop period (DIVERGENCES #405); the laptop cannot afford 20 Hz snapshots + TF.
    period = float(settings.get("scene", {}).get("loop_period_s", 0.05))
    if not 0.01 <= period <= 1.0:
        raise ValueError("scene.loop_period_s must be within [0.01, 1.0]")
    edge_jump = settings.get("scene", {}).get("edge_jump_m")
    if edge_jump is not None:
        edge_jump = float(edge_jump)
        depth_edge_mask(np.zeros((1, 1)), edge_jump)  # validate at startup
    column = settings.get("scene", {}).get("base_column")
    if column is not None:
        column = {"radius": float(column["radius"]), "z_max": float(column["z_max"])}
        base_column_mask(np.zeros((1, 3)), np.eye(4), **column)  # validate at startup
    above = settings.get("scene", {}).get("drop_above")
    if above is not None:
        if column is None:
            raise ValueError("scene.drop_above requires scene.base_column")
        above = {"z_max": float(above["z_max"]), "bounds_xy": above["bounds_xy"]}
        above_workspace_mask(np.zeros((1, 3)), np.eye(4), **above)
    table = table_geometry(settings)
    sensors = None
    if table is not None:
        if args.sensors_config is None:
            raise ValueError(
                "Table replacement requires the same --sensors-config as bringup"
            )
        sensors = yaml.safe_load(args.sensors_config.read_text())
        if set(sensors.get("sensors", [])) != set(cameras):
            raise ValueError("Scene relay and MoveIt sensor lists differ")
    motion = RosMotionClient(RosMotionConfig(**settings.get("motion", {})))
    source = RosCameraSource(motion, settings.get("cameras"), cameras=cameras)
    lock, buffers = threading.Lock(), {name: deque(maxlen=8) for name in cameras}
    sent = {}
    checked = {name: deque(maxlen=8) for name in cameras}
    published = {name: deque(maxlen=16) for name in cameras}
    processed = {name: deque(maxlen=16) for name in cameras}
    subscriptions = []
    publishers = {
        name: motion.node.create_publisher(
            PointCloud2, f"/nero/{name}/scene_points", qos_profile_sensor_data
        )
        for name in cameras
    }
    status = motion.node.create_publisher(String, "/nero/scene_clouds/state", 1)
    broadcaster = TransformBroadcaster(motion.node)
    initial_model, model_changed = None, False
    settle, octomap_clears = None, 0
    if settings.get("scene", {}).get("clear_octomap_after_motion"):
        from std_srvs.srv import Empty

        from nero_runtime.ros_motion import ARM_JOINTS

        settle = SettleDetector(
            settle_s=float(settings["scene"].get("settle_s", 0.5))
        )
        clear_octomap = motion.node.create_client(Empty, "/clear_octomap")
    table_applied = False

    def receive(camera, message):
        cloud = RawCloud(message)
        with lock:
            buffers[camera].append(cloud)

    def filtered(camera, message):
        with lock:
            processed[camera].append(
                message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
            )

    for name in cameras:
        subscriptions.append(
            motion.node.create_subscription(
                PointCloud2,
                f"/nero/{name}/filtered_points",
                lambda message, camera=name: filtered(camera, message),
                qos_profile_sensor_data,
            )
        )
        subscriptions.append(
            motion.node.create_subscription(
                PointCloud2,
                f"/nero/{name}/points",
                lambda message, camera=name: receive(camera, message),
                qos_profile_sensor_data,
                raw=True,
            )
        )
    try:
        while motion.context.ok():
            state = {}
            try:
                model = motion.runtime().get("flange_source")
                if model:
                    initial_model = initial_model or model
                    model_changed = model_changed or model != initial_model
                if model_changed:
                    raise RuntimeError(
                        "Robot model changed; restart the complete scene stack"
                    )
                if table is not None:
                    if (
                        motion.runtime().get("sensors_config_sha256")
                        != hashlib.sha256(args.sensors_config.read_bytes()).hexdigest()
                    ):
                        raise RuntimeError("relay_and_moveit_sensors_config_mismatch")
                    # Reapply and read back; an absent box never authorizes clipping.
                    name = "nero_measured_table"
                    lo, hi = table["bounds"]
                    top = table["z"] + table["band"]
                    xyz = [*(0.5 * (lo + hi)), 0.5 * (table["bottom"] + top)]
                    size = [*(hi - lo), top - table["bottom"]]
                    if not table_applied:
                        if not motion.apply_box(name, xyz, size):
                            raise RuntimeError("measured_table_scene_update_failed")
                        table_applied = True
                    objects = motion.scene().world.collision_objects
                    actual = next((obj for obj in objects if obj.id == name), None)
                    if (
                        actual is None
                        or not actual.primitives
                        or not np.allclose(actual.primitives[0].dimensions, size)
                    ):
                        raise RuntimeError("measured_table_scene_readback_failed")
                    origin, local = actual.pose, actual.primitive_poses[0]
                    rotation = Rotation.from_quat([
                        origin.orientation.x,
                        origin.orientation.y,
                        origin.orientation.z,
                        origin.orientation.w,
                    ])
                    position = np.array([
                        origin.position.x,
                        origin.position.y,
                        origin.position.z,
                    ]) + rotation.apply([
                        local.position.x,
                        local.position.y,
                        local.position.z,
                    ])
                    local_rotation = Rotation.from_quat([
                        local.orientation.x,
                        local.orientation.y,
                        local.orientation.z,
                        local.orientation.w,
                    ])
                    if (
                        not np.allclose(position, xyz)
                        or (rotation * local_rotation).magnitude() > 1e-6
                    ):
                        raise RuntimeError("measured_table_scene_pose_readback_failed")
                if settle is not None:
                    q = motion.joints()
                    if settle.update(
                        [q[joint] for joint in ARM_JOINTS], time.monotonic()
                    ):
                        if not clear_octomap.wait_for_service(timeout_sec=1.0):
                            raise RuntimeError("clear_octomap_service_unavailable")
                        motion._wait(clear_octomap.call_async(Empty.Request()), 2.0)
                        # Pending captures are dropped, but the last acknowledged state
                        # is kept: resetting it reported a stale scene while the action
                        # that had just stopped was still finishing (#416).
                        with lock:
                            for name in cameras:
                                checked[name].clear()
                                buffers[name].clear()
                        octomap_clears += 1
                views = source.snapshot(timeout_s=0.2)
                for name, view in views.items():
                    meta = view["camera_meta"]
                    state[name] = {
                        "ok": False,
                        "reason": meta.get("projection_limitation")
                        or meta.get("camera_geometry_limitation"),
                    }
                    if not meta.get("projection_valid") or not meta.get(
                        "camera_geometry_valid"
                    ):
                        checked[name].clear()
                        continue
                    checked[name].append(meta)
                    # Standard point-cloud processing may finish after the next RGB-D pair.
                    # Keep the checked capture pose until its matching cloud arrives.
                    cloud = None
                    with lock:
                        for candidate in reversed(checked[name]):
                            captured = candidate.get("depth_t_capture_monotonic_s")
                            if (
                                captured is None
                                or not 0
                                <= time.monotonic() - captured
                                <= source.config.get(name, {}).get("max_age_s", 1.0)
                            ):
                                continue
                            cloud = capture_cloud(tuple(buffers[name]), candidate)
                            if cloud is not None:
                                cloud = cloud.message()
                                meta = candidate
                                break
                    if cloud is None:
                        # Its matching cloud has not arrived in this cycle. Keep reporting
                        # the last MoveIt-acknowledged capture rather than a reasonless
                        # ok=False, which stopped in-flight actions (DIVERGENCES #409);
                        # consumers still enforce scene_max_age_s on captured time.
                        with lock:
                            acknowledged = next(
                                (
                                    item
                                    for ns, item in reversed(published[name])
                                    if ns in processed[name]
                                ),
                                None,
                            )
                        state[name] = acknowledged or {
                            "ok": False,
                            "reason": "waiting_matching_cloud",
                        }
                        continue
                    state[name] = {
                        "ok": True,
                        "captured_monotonic_s": meta["depth_t_capture_monotonic_s"],
                        "source": meta["cam2world_source"],
                        "capture_uncertainty_s": source.config.get(name, {}).get(
                            "capture_uncertainty_s",
                            0.0
                            if motion.config.expected_hardware_mode == "mock"
                            else None,
                        ),
                        "table_replacement": "measured_table"
                        if table is not None
                        else "unavailable:table_unset",
                    }
                    stamp = RosCameraSource._stamp(cloud)
                    if sent.get(name) == stamp:
                        with lock:
                            acknowledged = next(
                                (
                                    item
                                    for ns, item in reversed(published[name])
                                    if ns in processed[name]
                                ),
                                None,
                            )
                        state[name] = acknowledged or {
                            "ok": False,
                            "reason": "waiting_moveit_filtered_cloud",
                            "processed_count": len(processed[name]),
                            "published_count": len(published[name]),
                        }
                        continue
                    matrix = np.asarray(meta["cam2world_cv"])
                    transform = TransformStamped()
                    transform.header.frame_id = motion.config.base_frame
                    transform.header.stamp = cloud.header.stamp
                    transform.child_frame_id = f"nero_scene_{name}_optical"
                    (
                        transform.transform.translation.x,
                        transform.transform.translation.y,
                        transform.transform.translation.z,
                    ) = matrix[:3, 3].tolist()
                    q = Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()
                    (
                        transform.transform.rotation.x,
                        transform.transform.rotation.y,
                        transform.transform.rotation.z,
                        transform.transform.rotation.w,
                    ) = q
                    broadcaster.sendTransform(transform)
                    output = deepcopy(cloud)
                    if edge_jump is not None:
                        output, count = drop_depth_edges(output, edge_jump)
                        state[name]["depth_edge_points_dropped"] = count
                    if column is not None:
                        output, count = drop_base_column(
                            output, matrix, column["radius"], column["z_max"], above
                        )
                        state[name]["base_column_points_dropped"] = count
                    if table is not None:
                        output, count = clip_table_cloud(
                            output, matrix, table, float(sensors[name]["max_range"])
                        )
                        state[name]["table_returns_clipped"] = count
                        state[name]["table_object"] = "nero_measured_table"
                    output.header.frame_id = transform.child_frame_id
                    publishers[name].publish(output)
                    state[name]["processing_evidence"] = "moveit_filtered_cloud"
                    with lock:
                        published[name].append((
                            meta["depth_stamp_ros_ns"],
                            dict(state[name]),
                        ))
                        acknowledged = next(
                            (
                                item
                                for ns, item in reversed(published[name])
                                if ns in processed[name]
                            ),
                            None,
                        )
                    state[name] = acknowledged or {
                        "ok": False,
                        "reason": "waiting_moveit_filtered_cloud",
                    }
                    sent[name] = stamp
                for name in cameras:
                    if name not in state:  # no snapshot this cycle (#409)
                        with lock:
                            state[name] = next(
                                (
                                    item
                                    for ns, item in reversed(published[name])
                                    if ns in processed[name]
                                ),
                                {"ok": False, "reason": "camera_snapshot_missing"},
                            )
            except (ValueError, RuntimeError, ImportError, OSError) as error:
                state = {name: {"ok": False, "reason": str(error)} for name in cameras}
            status.publish(String(data=json.dumps(state)))
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    finally:
        status.publish(
            String(
                data=json.dumps({
                    name: {"ok": False, "reason": "scene_relay_stopped"}
                    for name in cameras
                })
            )
        )
        source.close()
        motion.close(stop=False)


if __name__ == "__main__":
    main()
