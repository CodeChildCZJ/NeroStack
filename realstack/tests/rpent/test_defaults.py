from realstack.rpent.capabilities import CalibrationState, CapabilityState
from realstack.rpent.defaults import conservative_nero_capabilities


def test_conservative_defaults_do_not_claim_hardware_or_calibration():
    snapshot = conservative_nero_capabilities(revision=1, captured_at_monotonic_s=1.0)
    assert all(item.state is CapabilityState.UNAVAILABLE for item in snapshot.items.values())
    assert snapshot.items["calibration.T_base_cam_high"].calibration is CalibrationState.MISSING
    assert snapshot.items["control.cartesian"].reason_code == "DEPENDENCY_UNAVAILABLE"
