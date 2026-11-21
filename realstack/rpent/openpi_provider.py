"""NERO-specific OpenPI wire adapter for server-side RPent VLA inference."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
from openpi_client import image_tools

from realstack.core.clock import Clock

from .contracts import NERO_GRIPPER_MAX_M, NERO_VLA_MODEL_HORIZON
from .errors import ErrorCode, RPentError
from .policy_adapter import PolicyIntentAdapter
from .vla import PendingOperation, VLAOrchestrator

NERO_OPENPI_CAMERA_NAMES = ("cam_high", "cam_wrist")
NERO_OPENPI_GRIPPER_MAX_MM = NERO_GRIPPER_MAX_M * 1000.0
# Client-side pre-resize (2026-11-19). The server's first image step is
# ResizeImages(224) = the same openpi_client.image_tools.resize_with_pad, which
# is the identity on 224x224 input, so the model input is byte-identical while
# the upload drops from ~1.84 MB to ~0.30 MB per request (measured over the A800
# frp tunnel: 291 ms -> 139 ms median). Re-check if the server/training
# resolution ever changes.
NERO_OPENPI_IMAGE_SIZE = 224


def _validate_server_metadata(metadata: Mapping[str, Any] | None) -> None:
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise RPentError(
            ErrorCode.SCHEMA_MISMATCH, "NERO OpenPI server metadata must be a mapping"
        )
    wire_units = metadata.get("wire_units")
    # D27 strict mode (2026-11-16): every NERO serve process now declares
    # wire_units, so a server that does not declare it is rejected too.
    if wire_units != "deg_mm":
        raise RPentError(
            ErrorCode.SCHEMA_MISMATCH,
            "NERO OpenPI server wire_units must be deg_mm",
            details={
                "wire_units": wire_units,
                "expected_wire_units": "deg_mm",
                "config_name": metadata.get("config_name"),
            },
        )
    if "model_horizon" in metadata:
        horizon = metadata["model_horizon"]
        if (
            not isinstance(horizon, int)
            or isinstance(horizon, bool)
            or horizon != NERO_VLA_MODEL_HORIZON
        ):
            raise RPentError(
                ErrorCode.SCHEMA_MISMATCH,
                "NERO OpenPI server model_horizon must be integer 10",
                details={
                    "model_horizon": horizon,
                    "expected_model_horizon": NERO_VLA_MODEL_HORIZON,
                },
            )


def encode_nero_openpi_observation(
    observation: Mapping[str, Any], task_text: str
) -> dict[str, Any]:
    """Encode RPent qpos8 (rad, normalized gripper) for the deployed OpenPI wire."""
    frames = observation.get("frames")
    state = observation.get("state")
    if not isinstance(frames, Mapping) or not isinstance(state, Mapping):
        raise RPentError(
            ErrorCode.SCHEMA_MISMATCH,
            "NERO policy observation requires frames and state mappings",
        )
    images: dict[str, np.ndarray] = {}
    for camera in NERO_OPENPI_CAMERA_NAMES:
        image = np.asarray(frames.get(camera))
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise RPentError(
                ErrorCode.SCHEMA_MISMATCH,
                f"NERO {camera} policy image must be uint8 [H,W,3]",
            )
        images[camera] = np.asarray(
            image_tools.resize_with_pad(
                image, NERO_OPENPI_IMAGE_SIZE, NERO_OPENPI_IMAGE_SIZE
            ),
            dtype=np.uint8,
        )
    qpos = np.asarray(state.get("joint_position"), dtype=np.float64)
    if qpos.shape != (8,) or not np.all(np.isfinite(qpos)):
        raise RPentError(
            ErrorCode.SCHEMA_MISMATCH,
            "NERO policy state must contain finite qpos8",
        )
    if not 0.0 <= float(qpos[7]) <= 1.0:
        raise RPentError(
            ErrorCode.SCHEMA_MISMATCH,
            "NERO policy gripper state must be normalized to [0,1]",
        )
    if not isinstance(task_text, str) or not task_text.strip():
        raise RPentError(ErrorCode.INVALID_ARGUMENT, "NERO policy task must be non-empty")

    model_state = np.empty(8, dtype=np.float32)
    model_state[:7] = np.degrees(qpos[:7])
    model_state[7] = qpos[7] * NERO_OPENPI_GRIPPER_MAX_MM
    return {
        "observation/image": images["cam_high"],
        "observation/wrist_image": images["cam_wrist"],
        "observation/state": model_state,
        "prompt": task_text,
    }


def decode_nero_openpi_actions(actions: Any) -> np.ndarray:
    """Decode a complete OpenPI deg/mm horizon to RPent rad/normalized qpos8."""
    raw = np.asarray(actions, dtype=np.float64)
    expected = (NERO_VLA_MODEL_HORIZON, 8)
    if raw.shape != expected:
        raise RPentError(
            ErrorCode.INVALID_ARGUMENT,
            f"NERO OpenPI actions must have shape {expected}, got {raw.shape}",
        )
    if not np.all(np.isfinite(raw)):
        raise RPentError(ErrorCode.INVALID_ARGUMENT, "NERO OpenPI actions are non-finite")
    if np.any(raw[:, 7] < 0.0) or np.any(
        raw[:, 7] > NERO_OPENPI_GRIPPER_MAX_MM
    ):
        raise RPentError(
            ErrorCode.INVALID_ARGUMENT,
            "NERO OpenPI gripper actions must be within [0,76] mm",
        )

    canonical = raw.copy()
    canonical[:, :7] = np.radians(canonical[:, :7])
    canonical[:, 7] /= NERO_OPENPI_GRIPPER_MAX_MM
    canonical.flags.writeable = False
    return canonical


@dataclass
class _ConvertedPendingOperation:
    pending: PendingOperation[Any]

    def result(self, timeout_s: float) -> np.ndarray:
        return decode_nero_openpi_actions(self.pending.result(timeout_s))

    def cancel(self) -> None:
        self.pending.cancel()


class NeroOpenPIProvider:
    """Validate handshake metadata, then adapt async OpenPI wire inference.

    The composition root supplies the connected transport's metadata() result.
    A failed metadata read must propagate there, rather than become legacy None.
    """

    def __init__(
        self,
        submit_wire_inference: Callable[
            [Mapping[str, Any]], PendingOperation[Any]
        ],
        *,
        server_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not callable(submit_wire_inference):
            raise TypeError("submit_wire_inference must be callable")
        _validate_server_metadata(server_metadata)
        self._submit_wire_inference = submit_wire_inference

    def submit(
        self, observation: Mapping[str, Any], task_text: str
    ) -> PendingOperation[np.ndarray]:
        payload = encode_nero_openpi_observation(observation, task_text)
        pending = self._submit_wire_inference(payload)
        if not callable(getattr(pending, "result", None)) or not callable(
            getattr(pending, "cancel", None)
        ):
            raise TypeError("OpenPI submitter must return a cancel-aware pending operation")
        return _ConvertedPendingOperation(pending)


def build_nero_openpi_orchestrator(
    *,
    clock: Clock,
    adapter: PolicyIntentAdapter,
    capture_observation: Callable[[], Mapping[str, Any]],
    submit_wire_inference: Callable[
        [Mapping[str, Any]], PendingOperation[Any]
    ],
    submit_execution: Callable[
        [object, int, float], PendingOperation[Mapping[str, Any]]
    ],
    check_start_precondition: Callable[[str], bool],
    server_metadata: Mapping[str, Any] | None = None,
) -> VLAOrchestrator:
    """Build the server-side VLA path with the required NERO unit boundary."""
    provider = NeroOpenPIProvider(
        submit_wire_inference, server_metadata=server_metadata
    )
    return VLAOrchestrator(
        clock,
        adapter,
        capture_observation,
        provider.submit,
        submit_execution,
        check_start_precondition,
    )
