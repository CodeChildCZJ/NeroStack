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

"""Fold joint zero offsets into URDF joint origins (geometry only).

``true_angle = reading + offset``. Each revolute joint origin rotation R becomes
``R @ Rot(axis, offset)``, so ``FK_new(q) == FK_old(q + offset)`` for every q while
joint readings, commands and recorded data stay raw encoder values.
"""

import math
from pathlib import Path

JOINTS = [f"joint{i}" for i in range(1, 8)]
MAX_OFFSET_DEG = 5.0  # larger values are almost surely a unit or file mix-up


def load_offsets(path):
    """Read and validate a joint zero-offset yaml; returns {joint: radians}."""
    import yaml

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"joint zero-offset file not found: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or data.get("unit") != "deg":
        raise ValueError(f"{path}: joint zero offsets must declare unit: deg")
    names, values = data.get("joint_names"), data.get("offset_deg")
    if names != JOINTS:
        raise ValueError(f"{path}: joint_names must be exactly {JOINTS}, got {names}")
    if not isinstance(values, list) or len(values) != len(JOINTS):
        raise ValueError(f"{path}: offset_deg must list {len(JOINTS)} values")
    out = {}
    for name, value in zip(names, values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: {name} offset is not a number: {value!r}")
        if not math.isfinite(value) or abs(value) > MAX_OFFSET_DEG:
            raise ValueError(
                f"{path}: {name} offset {value} deg outside +-{MAX_OFFSET_DEG} deg"
            )
        out[name] = math.radians(float(value))
    return out


def _matmul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)
    ]


def rpy_to_matrix(rpy):
    """URDF fixed-axis rpy: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def axis_angle_matrix(axis, angle):
    """Rodrigues rotation about a (normalised) axis."""
    norm = math.sqrt(sum(c * c for c in axis))
    if not norm > 1e-12:
        raise ValueError(f"degenerate joint axis {axis}")
    x, y, z = (c / norm for c in axis)
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]


def matrix_to_rpy(m):
    """Invert ``rpy_to_matrix`` robustly, including at/near pitch = +-pi/2.

    Roll is taken first; yaw and pitch are then read from ``M = R @ Rx(roll)^T =
    Rz(yaw) @ Ry(pitch)``, whose entries are well conditioned even in gimbal
    lock (any roll error there is absorbed into yaw).
    """
    if math.hypot(m[2][1], m[2][2]) < 1e-12:
        roll = 0.0  # exact gimbal lock: roll and yaw are interchangeable
    else:
        roll = math.atan2(m[2][1], m[2][2])
    cr, sr = math.cos(roll), math.sin(roll)
    rx_t = [[1.0, 0.0, 0.0], [0.0, cr, sr], [0.0, -sr, cr]]
    n = _matmul(m, rx_t)
    yaw = math.atan2(-n[0][1], n[1][1])
    cy, sy = math.cos(yaw), math.sin(yaw)
    pitch = math.atan2(-n[2][0], cy * n[0][0] + sy * n[1][0])
    return roll, pitch, yaw


def _floats(text, default, what):
    if text is None:
        return default
    parts = text.split()
    if len(parts) != 3:
        raise ValueError(f"{what} must have three components, got {text!r}")
    return tuple(float(v) for v in parts)


def apply_offsets(robot, offsets_rad):
    """Fold offsets (radians) into ``robot`` (an ElementTree <robot>) in place.

    Joints with a zero offset are left byte-for-byte untouched. Returns a log line.
    """
    applied = []
    for name, delta in offsets_rad.items():
        joints = robot.findall(f"joint[@name='{name}']")
        if len(joints) != 1:
            raise ValueError(f"URDF must contain exactly one joint {name!r}")
        if delta == 0.0:
            continue
        joint = joints[0]
        if joint.get("type") not in {"revolute", "continuous"}:
            raise ValueError(f"{name} is {joint.get('type')!r}, not revolute")
        axis_el = joint.find("axis")
        axis = _floats(
            None if axis_el is None else axis_el.get("xyz"), (1.0, 0.0, 0.0), "axis"
        )
        origin = joint.find("origin")
        if origin is None:
            origin = joint.makeelement("origin", {"xyz": "0 0 0"})
            joint.insert(0, origin)
        rpy = _floats(origin.get("rpy"), (0.0, 0.0, 0.0), "origin rpy")
        target = _matmul(rpy_to_matrix(rpy), axis_angle_matrix(axis, delta))
        new_rpy = matrix_to_rpy(target)
        back = rpy_to_matrix(new_rpy)
        err = max(abs(back[i][j] - target[i][j]) for i in range(3) for j in range(3))
        if err > 1e-12:
            raise ValueError(f"{name}: rpy round trip error {err:.3g}")
        origin.set("rpy", " ".join(repr(v) for v in new_rpy))
        applied.append(f"{name}={math.degrees(delta):+.4f}deg")
    if not applied:
        return "joint zero offsets: all zero, URDF unchanged"
    return (
        "joint zero offsets folded into URDF origins (geometry only, readings raw): "
        + " ".join(applied)
    )
