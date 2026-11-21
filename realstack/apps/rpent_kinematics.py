"""Offline NERO model diagnostics; no live motion or capability is installed."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np

from realstack.config.calib import load_joint_limits
from realstack.config.schema import Profile
from realstack.dynamics.kinematics import IKOptions, load_nero_kinematics, rigid_transform
from realstack.rpent.calibration import CalibrationArtifact, missing_artifact
from realstack.rpent.errors import ErrorCode, RPentError


class NeroKinematicsDiagnostics:
    """Use the current profile limits and an explicit flange/TCP convention.

    All results remain nominal-model diagnostics, including successful IK.
    In particular, this object is never an ObservationSources.fk_flange provider.
    """

    def __init__(self, profile: Profile, *, robot_serial: str | None = None):
        path = Path(profile.safety.joint_limits_file).resolve()
        raw = path.read_bytes()
        limits = load_joint_limits(path)
        if path.read_bytes() != raw:
            raise ValueError("joint limit file changed while loading")
        if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("profile joint limits must be finite increasing pairs")
        self._limits = limits.copy()
        self._limits.flags.writeable = False
        self._limits_path = str(path)
        self._limits_sha256 = hashlib.sha256(raw).hexdigest()
        self._model = load_nero_kinematics()
        self._robot_serial = robot_serial

    def describe(self) -> dict:
        return {
            "diagnostic_only": True,
            "hardware_validated": False,
            "motion_authorized": False,
            "path_validated": False,
            "base_frame": "nero_base",
            "model_base_link": self._model.base_frame,
            "model_flange_link": self._model.tip_frame,
            "model_sha256": self._model.model_sha256,
            "joint_names": list(self._model.joint_names),
            "joint_unit": "rad",
            "translation_unit": "m",
            "joint_limits_rad": self._limits.tolist(),
            "limits_source": self._limits_path,
            "limits_sha256": self._limits_sha256,
        }

    def _tool(self, frame: str, tcp: CalibrationArtifact | None):
        if frame == "nero_flange":
            if tcp is not None:
                raise ValueError("a TCP artifact cannot be applied to a flange request")
            return None
        if frame != "nero_tcp":
            raise ValueError("frame must be nero_flange or nero_tcp")
        if tcp is None:
            missing_artifact("T_tcp_flange")
        if not self._robot_serial or not tcp.robot_serial:
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "TCP verification requires both robot serials")
        tcp.verify(
            expected_kind="T_tcp_flange",
            expected_schema="nero.calib.T_flange_tcp.v1",
            robot_serial=self._robot_serial,
        )
        if tcp.payload.get("from_frame") != "nero_tcp" or tcp.payload.get("to_frame") != "nero_flange":
            raise RPentError(ErrorCode.CALIBRATION_INVALID, "TCP artifact frame direction mismatch")
        return rigid_transform(tcp.payload["matrix"], name="T_tcp_flange")

    def fk(self, q_rad, *, frame: str = "nero_flange", tcp: CalibrationArtifact | None = None) -> dict:
        q = np.asarray(q_rad, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("q_rad must contain seven finite radians")
        if np.any(q < self._limits[:, 0]) or np.any(q > self._limits[:, 1]):
            raise ValueError("joint positions are outside the selected profile limits")
        tool = self._tool(frame, tcp)
        return {
            **self.describe(),
            "from_frame": frame,
            "to_frame": "nero_base",
            "matrix": self._model.fk(q, tip_to_tool=tool).tolist(),
            "tcp_artifact_id": None if tcp is None else tcp.artifact_id,
        }

    def inverse(
        self,
        target,
        seed_rad,
        *,
        frame: str = "nero_flange",
        tcp: CalibrationArtifact | None = None,
        options: IKOptions | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> dict:
        tool = self._tool(frame, tcp)
        result = self._model.inverse(
            target, seed_rad, joint_limits_rad=self._limits, tip_to_tool=tool,
            options=options, cancelled=cancelled,
        )
        return {
            **self.describe(),
            "from_frame": frame,
            "to_frame": "nero_base",
            "tcp_artifact_id": None if tcp is None else tcp.artifact_id,
            "success": result.success,
            "q_rad": None if result.q_rad is None else result.q_rad.tolist(),
            "position_error_m": result.position_error_m,
            "orientation_error_rad": result.orientation_error_rad,
            "evaluations": result.evaluations,
            "reason": result.reason,
        }
