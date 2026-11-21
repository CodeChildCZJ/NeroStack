import hashlib
import json
from datetime import datetime

import numpy as np
import pytest

from realstack.rpent.calibration import CalibrationArtifact
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.evaluation import EpisodeLabel, LabelSource, Outcome
from realstack.rpent.rpc import RPCDispatcher, RPCRequest
from realstack.rpent.serialization import SerializationError, to_jsonable
from realstack.rpent.upstream import UpstreamMethodMap


def test_calibration_requires_matching_checksum_and_serials():
    payload = {"status": "validated", "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "unit": "m", "from_frame": "camera", "to_frame": "base"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    artifact = CalibrationArtifact("id", "T_base_cam_high", "1", "transform.v1", payload, digest, "2026-01-01Z", "calibration", robot_serial="r1", sensor_serial="c1")
    artifact.verify(robot_serial="r1", sensor_serial="c1", expected_kind="T_base_cam_high", expected_schema="transform.v1")
    with pytest.raises(RPentError) as raised:
        artifact.verify(robot_serial="r2", sensor_serial="c1")
    assert raised.value.code is ErrorCode.CALIBRATION_INVALID


@pytest.mark.parametrize(
    "status",
    ["candidate", "candidate_requires_independent_validation", "rejected", "VALIDATED", None, True, False, 1],
)
def test_calibration_requires_explicit_validated_status(status):
    payload = {
        "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "unit": "m",
        "from_frame": "camera",
        "to_frame": "base",
    }
    if status is not None:
        payload["status"] = status
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    artifact = CalibrationArtifact("id", "T_base_cam_high", "1", "transform.v1", payload, digest, "2026-01-01Z", "calibration")

    with pytest.raises(RPentError) as raised:
        artifact.verify()

    assert raised.value.code is ErrorCode.CALIBRATION_INVALID
    assert raised.value.details["status"] is status


def test_rpc_returns_stable_error_without_traceback_leakage():
    dispatcher = RPCDispatcher({"boom": lambda: (_ for _ in ()).throw(RuntimeError("secret"))})
    response = dispatcher.dispatch(RPCRequest("boom", "req", {}))
    assert response.ok is False
    assert response.error["code"] == ErrorCode.INTERNAL.value
    assert "secret" not in str(response.error)


def test_serialization_rejects_nonfinite_values():
    with pytest.raises(SerializationError):
        to_jsonable(np.array([np.nan]))


def test_real_robot_task_label_needs_scene_reset_provenance():
    label = EpisodeLabel("episode", Outcome.SUCCESS, LabelSource.OPERATOR, "operator", 1.0, None)
    with pytest.raises(RPentError):
        label.validate_for_real_robot()


def test_upstream_method_names_match_verified_rpent_surface():
    methods = UpstreamMethodMap()
    assert methods.get_env_meta == "env.get_env_meta"
    assert methods.get_action_spec == "env.get_action_spec"
    assert methods.capabilities == "robot.capabilities"
    assert methods.chunk_step == "env.chunk_step"
    assert methods.request_stop == "env.request_stop"
    assert methods.reset == "env.reset"
    assert methods.step == "env.step"
    assert methods.get_task_language == "env.get_task_language"
    assert methods.get_camera_meta == "env.get_camera_meta"
    assert methods.render_camera == "env.render_camera"
    assert methods.vla_act == "env.vla_act"


def test_expired_or_malformed_transform_is_rejected():
    payload = {"status": "validated", "matrix": [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "unit": "m", "from_frame": "camera", "to_frame": "base"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    artifact = CalibrationArtifact("id", "T_base_cam_high", "1", "transform.v1", payload, digest, "2026-01-01Z", "calibration")
    with pytest.raises(RPentError):
        artifact.verify()


def test_rpc_rejects_schema_mismatch_empty_id_and_oversized_payload():
    dispatcher = RPCDispatcher({"ok": lambda: True}, maximum_payload_bytes=16)
    mismatch = dispatcher.dispatch(RPCRequest("ok", "req", {}, schema_version="old"))
    assert mismatch.error["code"] == ErrorCode.SCHEMA_MISMATCH.value
    empty = dispatcher.dispatch(RPCRequest("ok", "", {}))
    assert empty.error["code"] == ErrorCode.INVALID_ARGUMENT.value
    large = dispatcher.dispatch(RPCRequest("ok", "req", {"x": "a" * 100}))
    assert large.error["code"] == ErrorCode.INVALID_ARGUMENT.value
    missing = dispatcher.dispatch(RPCRequest("missing", "req", {}))
    assert missing.error["code"] == ErrorCode.METHOD_NOT_FOUND.value

def test_calibration_rejects_timezone_naive_expiry_or_verification_time():
    payload = {"status": "validated", "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "unit": "m", "from_frame": "camera", "to_frame": "base"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    artifact = CalibrationArtifact("id", "T_base_cam_high", "1", "transform.v1", payload, digest, "2026-01-01Z", "calibration", valid_until_utc="2030-01-01T00:00:00")
    with pytest.raises(RPentError) as raised:
        artifact.verify()
    assert raised.value.code is ErrorCode.CALIBRATION_INVALID
    aware_expiry = CalibrationArtifact("id", "T_base_cam_high", "1", "transform.v1", payload, digest, "2026-01-01Z", "calibration", valid_until_utc="2030-01-01T00:00:00Z")
    with pytest.raises(RPentError):
        aware_expiry.verify(now_utc=datetime(2027, 1, 1))
