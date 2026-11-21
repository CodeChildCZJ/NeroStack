import warnings

import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.rpent.contracts import MutationContext, VLAActRequest
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.openpi_provider import (
    NeroOpenPIProvider,
    build_nero_openpi_orchestrator,
    decode_nero_openpi_actions,
    encode_nero_openpi_observation,
)
from realstack.rpent.policy_adapter import PolicyIntentAdapter


class Immediate:
    def __init__(self, value):
        self.value = value
        self.cancelled = False

    def result(self, timeout_s):
        del timeout_s
        return self.value

    def cancel(self):
        self.cancelled = True


SERVER_METADATA = {"wire_units": "deg_mm", "model_horizon": 10}


def _observation():
    return {
        "fresh": True,
        "observation_ref": "snapshot-7",
        "sequence": 7,
        "frames": {
            "cam_high": np.zeros((4, 5, 3), dtype=np.uint8),
            "cam_wrist": np.ones((4, 5, 3), dtype=np.uint8),
        },
        "state": {"joint_position": np.r_[np.full(7, np.pi / 2), 0.5]},
    }


def test_openpi_provider_encodes_rad_and_normalized_gripper_as_deg_mm():
    payload = encode_nero_openpi_observation(_observation(), "pick the sponge")
    assert set(payload) == {
        "observation/image",
        "observation/wrist_image",
        "observation/state",
        "prompt",
    }
    assert np.allclose(payload["observation/state"][:7], 90.0)
    assert payload["observation/state"][7] == pytest.approx(38.0)
    assert payload["prompt"] == "pick the sponge"


def test_openpi_provider_pre_resizes_images_like_server_resize_images():
    from openpi_client import image_tools

    rng = np.random.default_rng(0)
    high = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    wrist = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    obs = _observation()
    obs["frames"] = {"cam_high": high, "cam_wrist": wrist}
    payload = encode_nero_openpi_observation(obs, "pick the sponge")
    for key, raw in (("observation/image", high), ("observation/wrist_image", wrist)):
        sent = payload[key]
        assert sent.shape == (224, 224, 3) and sent.dtype == np.uint8
        # Server ResizeImages(224) on the raw frame == what we now send, and is a
        # no-op on the pre-resized frame: the model input is byte-identical.
        assert np.array_equal(sent, image_tools.resize_with_pad(raw, 224, 224))
        assert np.array_equal(image_tools.resize_with_pad(sent, 224, 224), sent)


def test_openpi_provider_decodes_only_complete_deg_mm_horizon():
    raw = np.zeros((10, 8))
    raw[:, :7] = 45.0
    raw[:, 7] = 38.0
    canonical = decode_nero_openpi_actions(raw)
    assert canonical.shape == (10, 8)
    assert np.allclose(canonical[:, :7], np.pi / 4)
    assert np.allclose(canonical[:, 7], 0.5)
    assert canonical.flags.writeable is False

    for invalid in (
        np.zeros((8, 8)),
        np.zeros((10, 7)),
        np.full((10, 8), np.nan),
        np.c_[np.zeros((10, 7)), np.full(10, 76.01)],
    ):
        with pytest.raises(RPentError) as raised:
            decode_nero_openpi_actions(invalid)
        assert raised.value.code is ErrorCode.INVALID_ARGUMENT


def test_provider_preserves_cancellation_and_validates_on_result():
    pending = Immediate(np.zeros((8, 8)))
    provider = NeroOpenPIProvider(
        lambda payload: pending, server_metadata=SERVER_METADATA
    )
    converted = provider.submit(_observation(), "pick")
    converted.cancel()
    assert pending.cancelled is True
    with pytest.raises(RPentError, match="shape"):
        converted.result(1.0)


@pytest.mark.parametrize("units", ["rad_grip01", "rad_m", "", False, ["deg_mm"]])
def test_provider_rejects_declared_wrong_units_before_any_inference(units):
    calls = []
    metadata = {"wire_units": units, "model_horizon": 10, "config_name": "train"}
    with pytest.raises(RPentError, match="wire_units") as raised:
        NeroOpenPIProvider(
            lambda payload: calls.append(payload), server_metadata=metadata
        )
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH
    assert raised.value.details["wire_units"] == units
    assert raised.value.details["config_name"] == "train"
    assert calls == []


@pytest.mark.parametrize("metadata", [None, {}, {"wire_units": None, "model_horizon": 10}])
def test_provider_rejects_legacy_metadata_without_wire_units(metadata):
    # D27 strict mode: an undeclared unit contract is refused, not warned about.
    calls = []
    with pytest.raises(RPentError, match="wire_units") as raised:
        NeroOpenPIProvider(
            lambda payload: calls.append(payload) or Immediate(np.zeros((10, 8))),
            server_metadata=metadata,
        )
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH
    assert raised.value.details["wire_units"] is None
    assert calls == []


@pytest.mark.parametrize("horizon", [8, 0, "10", 10.0, True, None, [10]])
def test_provider_rejects_declared_invalid_horizon(horizon):
    with pytest.raises(RPentError, match="model_horizon") as raised:
        NeroOpenPIProvider(
            lambda payload: None,
            server_metadata={"wire_units": "deg_mm", "model_horizon": horizon},
        )
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH


@pytest.mark.parametrize("metadata", [[], "deg_mm", 10])
def test_provider_rejects_malformed_metadata(metadata):
    with pytest.raises(RPentError, match="metadata must be a mapping"):
        NeroOpenPIProvider(lambda payload: None, server_metadata=metadata)


def test_provider_allows_missing_horizon_during_metadata_transition():
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        NeroOpenPIProvider(
            lambda payload: None, server_metadata={"wire_units": "deg_mm"}
        )
    assert recorded == []


def test_builder_connects_openpi_wire_to_canonical_execution_boundary():
    submissions = []
    payloads = []
    adapter = PolicyIntentAdapter(
        lambda chunk, token: submissions.append(chunk) or chunk,
        lambda reason: None,
    )
    raw = np.zeros((10, 8))
    raw[:, :7] = 45.0
    raw[:, 7] = 38.0

    def submit_wire(payload):
        payloads.append(payload)
        return Immediate(raw)

    orchestrator = build_nero_openpi_orchestrator(
        clock=FakeClock(),
        adapter=adapter,
        capture_observation=_observation,
        submit_wire_inference=submit_wire,
        submit_execution=lambda submission, ticks, deadline: Immediate(
            {"status": "COMPLETED", "executed_ticks": ticks}
        ),
        check_start_precondition=lambda value: value == "HOME_START_REQUIRED",
        server_metadata=SERVER_METADATA,
    )
    request = VLAActRequest(
        MutationContext("session", 1, "request", "idem", 0, 100.0),
        "pick",
        "pi05_nero_joint",
        8,
        100,
        10.0,
        60.0,
    )
    result = orchestrator.run(request)

    assert result.executed_ticks == 8
    assert len(payloads) == 1
    assert len(submissions) == 1
    assert np.allclose(submissions[0].positions_rad, np.pi / 4)
    assert np.allclose(submissions[0].gripper_opening_m, 0.038)


def test_builder_rejects_wrong_metadata_before_capture_or_execution():
    calls = []
    adapter = PolicyIntentAdapter(
        lambda chunk, token: calls.append("intent"), lambda reason: None
    )
    with pytest.raises(RPentError, match="wire_units"):
        build_nero_openpi_orchestrator(
            clock=FakeClock(),
            adapter=adapter,
            capture_observation=lambda: calls.append("observe"),
            submit_wire_inference=lambda payload: calls.append("infer"),
            submit_execution=lambda submission, ticks, deadline: calls.append("execute"),
            check_start_precondition=lambda value: calls.append("precondition"),
            server_metadata={"wire_units": "rad_grip01", "model_horizon": 10},
        )
    assert calls == []
