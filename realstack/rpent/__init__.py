"""RPent/HarnessVLA compatibility boundary for realstack.

This package contains transport-neutral contracts and coordination only. Hardware,
SensorHub, SafetyChain, watchdog, arbiter and control-loop ownership stay in their
existing realstack layers and are injected at the composition root.
"""

from .capabilities import (
    CalibrationState,
    CapabilityResolver,
    CapabilitySnapshot,
    CapabilityState,
    CapabilityStatus,
    HealthState,
    nero_capability_contracts,
    unavailable_calibration,
)
from .contracts import (
    AbsoluteJointChunk,
    EnvLifecycle,
    EnvState,
    MutationContext,
    NERO_VLA_EXECUTION_HORIZON,
    NERO_VLA_MODEL_HORIZON,
    ResetMode,
    ResetRequest,
    VLAActRequest,
)
from .defaults import conservative_nero_capabilities
from .errors import ErrorCode, RPentError
from .http_transport import NeroHttpRpcServer, NeroRpcDispatch
from .integration import RPentComposition, RPentCompositionCallbacks, build_nero_rpent
from .lease import LeaseManager, SessionLease
from .openpi_provider import (
    NeroOpenPIProvider,
    build_nero_openpi_orchestrator,
    decode_nero_openpi_actions,
    encode_nero_openpi_observation,
)
from .robot_spec import RobotSpec, nero_robot_spec
from .toolkit import Toolkit, nero_toolkit
from .upstream import NeroEnvFacade, nero_action_spec, nero_env_runtime_contract

__all__ = [
    "AbsoluteJointChunk", "CalibrationState", "CapabilityResolver", "CapabilitySnapshot",
    "CapabilityState", "CapabilityStatus", "EnvLifecycle", "EnvState", "ErrorCode",
"HealthState", "LeaseManager", "NeroHttpRpcServer", "MutationContext", "NERO_VLA_EXECUTION_HORIZON",
    "NERO_VLA_MODEL_HORIZON", "NeroEnvFacade", "NeroRpcDispatch", "NeroOpenPIProvider", "RPentComposition",
    "RPentCompositionCallbacks", "RPentError", "ResetMode",
    "ResetRequest", "RobotSpec", "SessionLease", "Toolkit", "VLAActRequest",
    "build_nero_openpi_orchestrator", "build_nero_rpent", "conservative_nero_capabilities", "decode_nero_openpi_actions", "encode_nero_openpi_observation", "nero_action_spec", "nero_capability_contracts",
    "nero_env_runtime_contract", "nero_robot_spec", "nero_toolkit", "unavailable_calibration",
]
