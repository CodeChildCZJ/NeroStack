import pytest

from realstack.rpent.capabilities import (
    CalibrationState,
    CapabilityResolver,
    CapabilityState,
    CapabilityStatus,
    HealthState,
    nero_capability_contracts,
    unavailable_calibration,
)
from realstack.rpent.errors import ErrorCode, RPentError


def _status(name, state=CapabilityState.AVAILABLE, **kwargs):
    if name.startswith("calibration.T_") and "calibration" not in kwargs:
        kwargs["calibration"] = CalibrationState.VALID
    kwargs.setdefault("health", HealthState.HEALTHY)
    return CapabilityStatus(name, state, **kwargs)


def test_missing_calibration_propagates_to_cartesian_and_world_capabilities():
    resolver = CapabilityResolver(nero_capability_contracts())
    declared = {contract.capability_id: _status(contract.capability_id) for contract in nero_capability_contracts()}
    for name, artifact in (
        ("calibration.T_base_cam_high", "T_base_cam_high"),
        ("calibration.T_ee_cam_wrist", "T_ee_cam_wrist"),
        ("calibration.T_tcp_flange", "T_tcp_flange"),
    ):
        declared[name] = unavailable_calibration(name, artifact)
    declared["kinematics.fk"] = _status("kinematics.fk", CapabilityState.UNAVAILABLE, reason_code="MISSING_KINEMATIC_MODEL")
    declared["kinematics.ik"] = _status("kinematics.ik", CapabilityState.UNAVAILABLE, reason_code="MISSING_KINEMATIC_MODEL")

    snapshot = resolver.resolve(declared, revision=7, captured_at_monotonic_s=12.5)

    assert snapshot.items["observe.point_base.high"].state is CapabilityState.UNAVAILABLE
    assert snapshot.items["observe.point_base.wrist"].state is CapabilityState.UNAVAILABLE
    assert snapshot.items["observe.tcp_pose"].state is CapabilityState.UNAVAILABLE
    assert snapshot.items["control.cartesian"].state is CapabilityState.UNAVAILABLE
    assert snapshot.items["calibration.T_base_cam_high"].calibration is CalibrationState.MISSING
    with pytest.raises(RPentError) as raised:
        snapshot.require("control.cartesian")
    assert raised.value.code is ErrorCode.CAPABILITY_UNAVAILABLE


def test_depth_registration_is_degraded_only_when_dependencies_are_usable():
    resolver = CapabilityResolver(nero_capability_contracts())
    declared = {contract.capability_id: _status(contract.capability_id) for contract in nero_capability_contracts()}
    declared["observe.depth.registered_color"] = _status(
        "observe.depth.registered_color",
        CapabilityState.DEGRADED,
        reason_code="HIGH_LATENCY_CPU_PATH",
        constraints={"hot_path_allowed": False, "expected_latency_ms": 80},
    )
    snapshot = resolver.resolve(declared, revision=1, captured_at_monotonic_s=1.0)
    with pytest.raises(RPentError):
        snapshot.require("observe.depth.registered_color")
    assert snapshot.require("observe.depth.registered_color", allow_degraded=True).constraints["hot_path_allowed"] is False


def test_unreported_capability_fails_closed():
    resolver = CapabilityResolver(nero_capability_contracts())
    snapshot = resolver.resolve({}, revision=2, captured_at_monotonic_s=2.0)
    assert snapshot.items["observe.joint_state"].state is CapabilityState.UNAVAILABLE
    assert snapshot.items["observe.joint_state"].reason_code == "NOT_PROBED"


def test_duplicate_and_cyclic_capability_graphs_are_rejected():
    from realstack.rpent.capabilities import CapabilityContract
    with pytest.raises(ValueError, match="duplicate"):
        CapabilityResolver((CapabilityContract("a"), CapabilityContract("a")))
    with pytest.raises(ValueError, match="cycle"):
        CapabilityResolver((CapabilityContract("a", requires=("b",)), CapabilityContract("b", requires=("a",))))


def test_available_status_cannot_override_faulted_health_or_missing_calibration():
    resolver = CapabilityResolver(nero_capability_contracts())
    declared = {c.capability_id: _status(c.capability_id) for c in nero_capability_contracts()}
    declared["control.joint_absolute"] = _status("control.joint_absolute", health=HealthState.FAULTED)
    declared["calibration.T_tcp_flange"] = CapabilityStatus(
        "calibration.T_tcp_flange", CapabilityState.AVAILABLE,
        calibration=CalibrationState.MISSING, health=HealthState.HEALTHY,
    )
    snapshot = resolver.resolve(declared, revision=1, captured_at_monotonic_s=5.0)
    assert snapshot.items["control.joint_absolute"].state is CapabilityState.FAULTED
    assert snapshot.items["calibration.T_tcp_flange"].state is CapabilityState.UNAVAILABLE
    with pytest.raises(RPentError):
        snapshot.require("control.joint_absolute")

def test_depth_capabilities_are_camera_specific_with_high_aliases():
    contracts = {item.capability_id: item for item in nero_capability_contracts()}
    assert contracts["observe.depth.registered_color.high"].requires == (
        "observe.depth.raw.high",
        "calibration.depth_intrinsics.high",
        "calibration.color_intrinsics.high",
        "calibration.T_color_depth.high",
    )
    assert contracts["observe.depth.registered_color.wrist"].requires == (
        "observe.depth.raw.wrist",
        "calibration.depth_intrinsics.wrist",
        "calibration.color_intrinsics.wrist",
        "calibration.T_color_depth.wrist",
    )
    assert contracts["observe.depth.registered_color"].requires == (
        "observe.depth.registered_color.high",
    )


@pytest.mark.parametrize("camera,other", [("high", "wrist"), ("wrist", "high")])
@pytest.mark.parametrize("missing", ["observe.depth.raw", "calibration.color_intrinsics"])
def test_base_points_require_their_own_camera_depth(camera, other, missing):
    contracts = nero_capability_contracts()
    declared = {item.capability_id: _status(item.capability_id) for item in contracts}
    unavailable = f"{missing}.{camera}"
    declared[unavailable] = _status(unavailable, CapabilityState.UNAVAILABLE)

    snapshot = CapabilityResolver(contracts).resolve(
        declared, revision=2, captured_at_monotonic_s=5.0
    )

    with pytest.raises(RPentError) as raised:
        snapshot.require(f"observe.point_base.{camera}")
    assert raised.value.code is ErrorCode.CAPABILITY_UNAVAILABLE
    assert snapshot.items[f"observe.point_base.{camera}"].causes == (
        f"observe.depth.registered_color.{camera}",
    )
    assert snapshot.require(f"observe.point_base.{other}").state is CapabilityState.AVAILABLE
