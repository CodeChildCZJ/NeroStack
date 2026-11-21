"""Versioned calibration artifacts; missing values stay missing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping, Any
import hashlib
import json

import numpy as np

from .errors import ErrorCode, RPentError


@dataclass(frozen=True)
class CalibrationArtifact:
    artifact_id: str
    kind: str
    version: str
    payload_schema: str
    payload: Mapping[str, Any]
    checksum_sha256: str
    created_at_utc: str
    source: str
    robot_serial: str | None = None
    sensor_serial: str | None = None
    uncertainty: Mapping[str, float] | None = None
    valid_until_utc: str | None = None

    def verify(
        self,
        *,
        expected_kind: str | None = None,
        expected_schema: str | None = None,
        robot_serial: str | None = None,
        sensor_serial: str | None = None,
        now_utc: datetime | None = None,
        maximum_translation_uncertainty_m: float | None = None,
        maximum_rotation_uncertainty_deg: float | None = None,
    ) -> None:
        try:
            raw = json.dumps(self.payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration payload is not finite JSON") from exc
        digest = hashlib.sha256(raw).hexdigest()
        if digest != self.checksum_sha256:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration checksum mismatch", details={"artifact_id": self.artifact_id})
        if self.payload.get("status") != "validated":
            raise RPentError(
                ErrorCode.CALIBRATION_INVALID,
                "calibration artifact is not validated",
                details={"artifact_id": self.artifact_id, "status": self.payload.get("status")},
            )
        if expected_kind is not None and self.kind != expected_kind:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration kind mismatch")
        if expected_schema is not None and self.payload_schema != expected_schema:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration schema mismatch")
        if self.robot_serial is not None and robot_serial != self.robot_serial:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration robot serial mismatch")
        if self.sensor_serial is not None and sensor_serial != self.sensor_serial:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration sensor serial mismatch")
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None or now.utcoffset() is None:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration verification time must include a timezone")
        if self.valid_until_utc is not None:
            try:
                expires_at = datetime.fromisoformat(self.valid_until_utc.replace("Z", "+00:00"))
            except ValueError as exc:
                raise RPentError(ErrorCode.CALIBRATION_INVALID, "invalid calibration expiry timestamp") from exc
            if expires_at.tzinfo is None or expires_at.utcoffset() is None:
                raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration expiry must include a timezone")
            if now >= expires_at:
                raise RPentError(ErrorCode.CALIBRATION_INVALID, "calibration artifact expired")
        if self.kind.startswith("T_"):
            self._verify_transform()
        uncertainty = self.uncertainty or {}
        if maximum_translation_uncertainty_m is not None and uncertainty.get("translation_m", float("inf")) > maximum_translation_uncertainty_m:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "translation uncertainty exceeds the quality gate")
        if maximum_rotation_uncertainty_deg is not None and uncertainty.get("rotation_deg", float("inf")) > maximum_rotation_uncertainty_deg:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "rotation uncertainty exceeds the quality gate")

    def _verify_transform(self) -> None:
        if self.payload.get("unit") != "m" or not self.payload.get("from_frame") or not self.payload.get("to_frame"):
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "transform must declare meter units and frame direction")
        matrix = np.asarray(self.payload.get("matrix"), dtype=np.float64)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "transform must be a finite 4x4 matrix")
        if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "invalid homogeneous transform bottom row")
        rotation = matrix[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "transform rotation is not a proper orthonormal matrix")


def missing_artifact(kind: str) -> None:
    raise RPentError(ErrorCode.CALIBRATION_MISSING, f"validated calibration artifact {kind} is missing", details={"kind": kind})
