from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest

from realstack.apps.rpent_kinematics import NeroKinematicsDiagnostics
from realstack.config.loader import load_profile
from realstack.dynamics.kinematics import IKOptions, load_nero_kinematics
from realstack.rpent.calibration import CalibrationArtifact
from realstack.rpent.errors import ErrorCode, RPentError


@pytest.fixture
def diagnostic():
    return NeroKinematicsDiagnostics(load_profile("ref"), robot_serial="test-nero")


def artifact(**overrides):
    matrix = np.eye(4)
    matrix[:3, 3] = [0.03, 0, 0.11]
    payload = {
        "status": "validated", "unit": "m", "from_frame": "nero_tcp",
        "to_frame": "nero_flange", "matrix": matrix.tolist(), **overrides,
    }
    checksum = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return CalibrationArtifact(
        "test-tcp", "T_tcp_flange", "1", "nero.calib.T_flange_tcp.v1", payload,
        checksum, "2026-11-12T00:00:00Z", "synthetic-test", robot_serial="test-nero",
    )


def test_diagnostic_uses_selected_profile_limit_snapshot(tmp_path):
    path = tmp_path / "limits.yaml"
    path.write_text("unit: deg\nlimits:\n" + "  - [-1, 1]\n" * 7, encoding="utf-8")
    profile = load_profile("ref", overrides=[f"safety.joint_limits_file={path.as_posix()}"])
    diagnostic = NeroKinematicsDiagnostics(profile)
    result = diagnostic.fk(np.zeros(7))
    assert result["limits_source"] == str(path.resolve())
    assert result["limits_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert np.allclose(result["joint_limits_rad"], np.tile(np.deg2rad([-1, 1]), (7, 1)))
    path.write_text("unit: deg\nlimits:\n" + "  - [-90, 90]\n" * 7, encoding="utf-8")
    result["joint_limits_rad"][0][0] = -100
    with pytest.raises(ValueError, match="outside"):
        diagnostic.fk(np.full(7, 0.1))
    assert diagnostic.describe()["joint_limits_rad"][0][0] == pytest.approx(np.deg2rad(-1))


def test_flange_and_tcp_are_distinct_and_right_multiplied(diagnostic):
    q = np.array([0.3, -0.7, 0.2, 1.1, -0.5, 0.1, 0.4])
    tcp = artifact()
    flange = diagnostic.fk(q)
    tool = diagnostic.fk(q, frame="nero_tcp", tcp=tcp)
    assert np.allclose(tool["matrix"], np.asarray(flange["matrix"]) @ np.asarray(tcp.payload["matrix"]))
    assert tool["from_frame"] == "nero_tcp" and tool["to_frame"] == "nero_base"
    assert tool["hardware_validated"] is tool["motion_authorized"] is tool["path_validated"] is False
    assert tool["diagnostic_only"] is True
    assert tool["tcp_artifact_id"] == "test-tcp"
    json.dumps(tool, allow_nan=False)


@pytest.mark.parametrize("overrides", [
    {"status": "candidate"}, {"from_frame": "nero_flange", "to_frame": "nero_tcp"},
    {"unit": "mm"},
])
def test_invalid_tcp_never_falls_back_to_identity(diagnostic, overrides):
    with pytest.raises(RPentError) as invalid:
        diagnostic.fk(np.zeros(7), frame="nero_tcp", tcp=artifact(**overrides))
    assert invalid.value.code is ErrorCode.CALIBRATION_INVALID


def test_missing_serial_expired_and_wrong_schema_tcp_are_rejected(diagnostic):
    with pytest.raises(RPentError) as missing:
        diagnostic.inverse(np.eye(4), np.zeros(7), frame="nero_tcp")
    assert missing.value.code is ErrorCode.CALIBRATION_MISSING
    for tcp in (
        replace(artifact(), robot_serial=None),
        replace(artifact(), robot_serial="other-robot"),
        replace(artifact(), valid_until_utc="2000-01-01T00:00:00Z"),
        replace(artifact(), payload_schema="other-schema"),
        replace(artifact(), checksum_sha256="0" * 64),
    ):
        with pytest.raises(RPentError) as invalid:
            diagnostic.fk(np.zeros(7), frame="nero_tcp", tcp=tcp)
        assert invalid.value.code is ErrorCode.CALIBRATION_INVALID
    unbound = NeroKinematicsDiagnostics(load_profile("ref"))
    with pytest.raises(RPentError) as invalid:
        unbound.fk(np.zeros(7), frame="nero_tcp", tcp=artifact())
    assert invalid.value.code is ErrorCode.CALIBRATION_INVALID


def test_tcp_is_never_silently_applied_to_flange_or_unknown_frame(diagnostic):
    with pytest.raises(ValueError, match="flange request"):
        diagnostic.fk(np.zeros(7), tcp=artifact())
    with pytest.raises(ValueError, match="frame"):
        diagnostic.fk(np.zeros(7), frame="flange_link")


def test_ik_success_still_does_not_authorize_motion(diagnostic):
    q = np.array([0.3, -0.7, 0.2, 1.1, -0.5, 0.1, 0.4])
    tcp = artifact()
    target = diagnostic.fk(q, frame="nero_tcp", tcp=tcp)["matrix"]
    result = diagnostic.inverse(target, q + 0.03, frame="nero_tcp", tcp=tcp)
    assert result["success"] and result["position_error_m"] <= 1e-5
    assert result["hardware_validated"] is result["motion_authorized"] is False
    assert result["path_validated"] is False
    actual = diagnostic.fk(result["q_rad"], frame="nero_tcp", tcp=tcp)["matrix"]
    assert np.linalg.norm(np.asarray(actual)[:3, 3] - np.asarray(target)[:3, 3]) <= 1e-5
    json.dumps(result, allow_nan=False)


def test_failed_diagnostic_does_not_return_joint_action(diagnostic):
    target = load_nero_kinematics().fk(np.zeros(7))
    target[:3, 3] += 100
    result = diagnostic.inverse(target, np.zeros(7), options=IKOptions(max_evaluations=3))
    assert not result["success"] and result["q_rad"] is None
    assert result["reason"] == "EVALUATION_LIMIT"
    json.dumps(result, allow_nan=False)
