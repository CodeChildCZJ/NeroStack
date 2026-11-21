"""Known-current NERO capability snapshot.

Only composition roots that have actually connected the corresponding providers
may promote runtime capabilities to AVAILABLE.
"""
from __future__ import annotations

from .capabilities import (
    CapabilityResolver,
    CapabilityState,
    CapabilityStatus,
    HealthState,
    nero_capability_contracts,
    unavailable_calibration,
)


def conservative_nero_capabilities(*, revision: int, captured_at_monotonic_s: float):
    declared = {
        contract.capability_id: CapabilityStatus(
            contract.capability_id,
            CapabilityState.UNAVAILABLE,
            health=HealthState.UNKNOWN,
            reason_code="PROVIDER_NOT_CONNECTED",
        )
        for contract in nero_capability_contracts()
    }
    declared.update({
        "calibration.T_base_cam_high": unavailable_calibration("calibration.T_base_cam_high", "T_base_cam_high"),
        "calibration.T_ee_cam_wrist": unavailable_calibration("calibration.T_ee_cam_wrist", "T_ee_cam_wrist"),
        "calibration.T_tcp_flange": unavailable_calibration("calibration.T_tcp_flange", "T_tcp_flange"),
        "kinematics.fk": CapabilityStatus(
            "kinematics.fk", CapabilityState.UNAVAILABLE, reason_code="MISSING_VALIDATED_KINEMATIC_MODEL"
        ),
        "kinematics.ik": CapabilityStatus(
            "kinematics.ik", CapabilityState.UNAVAILABLE, reason_code="MISSING_VALIDATED_KINEMATIC_MODEL"
        ),
    })
    return CapabilityResolver(nero_capability_contracts()).resolve(
        declared,
        revision=revision,
        captured_at_monotonic_s=captured_at_monotonic_s,
    )
