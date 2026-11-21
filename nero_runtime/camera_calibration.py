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

"""Bind ROS CameraInfo messages to fixed files and shared intrinsics evidence."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np


def camera_info_file(settings, kind):
    """Load only local, checksum-matched driver calibration files."""
    import yaml

    url = urlparse(settings.get(f"{kind}_info_url") or "")
    if (
        url.scheme != "file"
        or url.netloc not in {"", "localhost"}
        or not url.path.startswith("/")
    ):
        raise ValueError(f"{kind}_info_url must be an absolute local file URL")
    path = Path(url2pathname(url.path))
    if hashlib.sha256(path.read_bytes()).hexdigest() != settings.get(
        f"{kind}_info_sha256"
    ):
        raise ValueError(f"{kind} CameraInfo checksum mismatch")
    value = yaml.safe_load(path.read_text())
    if (value["image_width"], value["image_height"]) != (640, 480):
        raise ValueError("DCW CameraInfo must describe the configured 640x480 grid")
    for key, size in (
        ("camera_matrix", 9),
        ("projection_matrix", 12),
        ("rectification_matrix", 9),
        ("distortion_coefficients", 5),
    ):
        data = np.asarray(value[key]["data"], float)
        if data.shape != (size,) or not np.isfinite(data).all():
            raise ValueError(f"Invalid CameraInfo {key}")
    if value["distortion_model"] != "plumb_bob":
        raise ValueError("DCW profile expects plumb_bob CameraInfo")
    if kind == "ir" and np.any(
        np.asarray(value["distortion_coefficients"]["data"]) != 0
    ):
        raise ValueError(
            "DCW depth profile requires zero distortion before rectification"
        )
    return value


def intrinsics_evidence(settings):
    path = settings.get("intrinsics_artifact")
    if not path:
        return None
    value = json.loads(Path(path).read_text())
    if value.get("valid_until_utc"):
        expiry = datetime.fromisoformat(value["valid_until_utc"].replace("Z", "+00:00"))
        if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
            raise ValueError("Intrinsics artifact expired or has no timezone")
    return value


def validate_camera_files(settings):
    """Check both driver files before a physical driver can be constructed."""
    from realstack.hw.cameras.intrinsics_calib import k_quality_problem

    color, depth = camera_info_file(settings, "color"), camera_info_file(settings, "ir")
    if settings.get("intrinsics_quality") == "factory":
        raise ValueError("DCW has no factory color intrinsics for the 640x480 grid")
    if settings.get("intrinsics_quality") == "validated":
        bad = k_quality_problem(
            "validated",
            intrinsics_evidence(settings),
            serial=settings.get("serial"),
            width=color["image_width"],
            height=color["image_height"],
            K=np.asarray(color["camera_matrix"]["data"]).reshape(3, 3),
            distortion_coeffs=color["distortion_coefficients"]["data"],
        )
        if bad:
            raise ValueError(bad)
    return color, depth


def camera_geometry(settings, rect_info, raw_info, *, mock=False):
    """Return reason, quality and evidence for the grid actually received."""
    from realstack.hw.cameras.intrinsics_calib import k_quality_problem

    quality = settings.get(
        "intrinsics_quality",
        "factory"
        if mock and settings.get("intrinsics_validated")
        else "unknown_unverified",
    )
    evidence = None
    try:
        evidence = intrinsics_evidence(settings)
        if not mock:
            if quality == "factory":
                raise ValueError(
                    "DCW has no factory color intrinsics for the 640x480 grid"
                )
            expected = camera_info_file(settings, "color")
            if raw_info is None:
                raise ValueError("Raw driver CameraInfo is unavailable")
            if (raw_info.width, raw_info.height) != (
                expected["image_width"],
                expected["image_height"],
            ) or raw_info.distortion_model != expected["distortion_model"]:
                raise ValueError(
                    "Raw CameraInfo grid/model differs from its fixed file"
                )
            for attr, key in (
                ("k", "camera_matrix"),
                ("d", "distortion_coefficients"),
                ("r", "rectification_matrix"),
                ("p", "projection_matrix"),
            ):
                if not np.allclose(
                    getattr(raw_info, attr), expected[key]["data"], rtol=0, atol=1e-9
                ):
                    raise ValueError(
                        f"Raw CameraInfo {attr} differs from its fixed file"
                    )
            expected_k = np.asarray(expected["projection_matrix"]["data"]).reshape(
                3, 4
            )[:, :3]
            if not np.allclose(
                np.asarray(rect_info.k).reshape(3, 3), expected_k, rtol=0, atol=1e-9
            ):
                raise ValueError(
                    "Rectified CameraInfo differs from the fixed projection matrix"
                )
        bad = k_quality_problem(
            quality,
            evidence,
            serial=settings.get("serial"),
            width=rect_info.width,
            height=rect_info.height,
            K=np.asarray(rect_info.k).reshape(3, 3),
            distortion_coeffs=rect_info.d,
        )
        return bad, quality, evidence
    except (ValueError, TypeError, OSError, KeyError) as error:
        return str(error), quality, evidence
