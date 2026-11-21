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

"""Reuse the checked realstack calibration artifacts for ROS consumers."""

from datetime import datetime, timezone


def checked_transform(settings, camera, flange_source, flange_pose=None):
    """Return validated optical-to-base (or optical-to-flange) calibration."""
    from realstack.perception.handeye import load_artifact
    from realstack.perception.rpent_upstream_views import (
        cam2world_static,
        cam2world_wrist,
    )

    if not flange_source or flange_source.get("kind") != "solver_fk":
        raise ValueError("Measured solver_fk calibration source is required")
    path = settings.get("handeye_artifact")
    if not path:
        raise ValueError("handeye_artifact is not configured")
    artifact = load_artifact(path)
    if artifact and artifact.get("valid_until_utc"):
        expiry = datetime.fromisoformat(
            artifact["valid_until_utc"].replace("Z", "+00:00")
        )
        if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
            raise ValueError("Calibration artifact expired or has no timezone")
    if camera == "cam_high":
        result = cam2world_static(
            artifact, sensor_serial=settings.get("serial"), flange_source=flange_source
        )
    elif camera == "cam_wrist":
        result = cam2world_wrist(
            artifact,
            flange_pose,
            sensor_serial=settings.get("serial"),
            flange_source=flange_source,
        )
    else:
        raise ValueError("Unknown NERO camera")
    if not result.ok:
        raise ValueError(result.error)
    return result.matrix, result.source
