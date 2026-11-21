"""D18: measured parameters stay diagnostic until independently verified."""
from dataclasses import replace

import pytest

from realstack.rpent.capabilities import (
    CalibrationState,
    CapabilityResolver,
    CapabilitySnapshot,
    CapabilityState,
    CapabilityStatus,
    HealthState,
    nero_capability_contracts,
)
from realstack.rpent.errors import RPentError


def _declared():
    return {
        item.capability_id: CapabilityStatus(
            item.capability_id,
            CapabilityState.AVAILABLE,
            calibration=CalibrationState.VALID,
            health=HealthState.HEALTHY,
        )
        for item in nero_capability_contracts()
    }


def _resolve(declared):
    return CapabilityResolver(nero_capability_contracts()).resolve(
        declared, revision=3, captured_at_monotonic_s=10.0
    )


@pytest.mark.parametrize("camera", ["high", "wrist"])
def test_unverified_intrinsics_degrade_geometry_but_not_rgb_joint_policy(camera):
    declared = _declared()
    name = f"calibration.color_intrinsics.{camera}"
    declared[name] = replace(
        declared[name], calibration=CalibrationState.UNVERIFIED,
        reason_code="COLOR_K_UNVERIFIED", constraints={"source": "measured_sift"},
    )
    snapshot = _resolve(declared)

    assert snapshot.items[name].state is CapabilityState.DEGRADED
    assert snapshot.items[name].reason_code == "COLOR_K_UNVERIFIED"
    assert snapshot.require(name, allow_degraded=True).constraints["source"] == "measured_sift"
    for capability in (name, f"observe.depth.registered_color.{camera}", f"observe.point_base.{camera}"):
        with pytest.raises(RPentError):
            snapshot.require(capability)
    assert snapshot.require("policy.vla_joint").state is CapabilityState.AVAILABLE


def test_unverified_intrinsics_get_a_default_diagnostic_reason():
    declared = _declared()
    name = "calibration.color_intrinsics.high"
    declared[name] = replace(declared[name], calibration=CalibrationState.UNVERIFIED)
    assert _resolve(declared).items[name].reason_code == "CALIBRATION_UNVERIFIED"


@pytest.mark.parametrize("name", ["calibration.T_base_cam_high", "calibration.T_tcp_flange"])
def test_unverified_required_transform_still_fails_closed(name):
    declared = _declared()
    declared[name] = replace(declared[name], calibration=CalibrationState.UNVERIFIED)
    snapshot = _resolve(declared)
    assert snapshot.items[name].state is CapabilityState.UNAVAILABLE
    with pytest.raises(RPentError):
        snapshot.require(name, allow_degraded=True)


@pytest.mark.parametrize("health,expiry,expected", [
    (HealthState.FAULTED, None, CapabilityState.FAULTED),
    (HealthState.UNKNOWN, None, CapabilityState.UNAVAILABLE),
    (HealthState.HEALTHY, 9.0, CapabilityState.UNAVAILABLE),
])
def test_unverified_does_not_hide_faults_or_expired_evidence(health, expiry, expected):
    declared = _declared()
    name = "calibration.color_intrinsics.high"
    declared[name] = replace(
        declared[name], calibration=CalibrationState.UNVERIFIED,
        health=health, valid_until_monotonic_s=expiry,
    )
    snapshot = _resolve(declared)
    assert snapshot.items[name].state is expected
    with pytest.raises(RPentError):
        snapshot.require(name, allow_degraded=True)


@pytest.mark.parametrize("allow_degraded", [False, True])
def test_forged_available_unverified_snapshot_cannot_skip_resolver(allow_degraded):
    name = "calibration.color_intrinsics.high"
    status = CapabilityStatus(
        name, CapabilityState.AVAILABLE, calibration=CalibrationState.UNVERIFIED,
        health=HealthState.HEALTHY,
    )
    snapshot = CapabilitySnapshot(1, 0.0, {name: status})
    with pytest.raises(RPentError):
        snapshot.require(name, allow_degraded=allow_degraded)
