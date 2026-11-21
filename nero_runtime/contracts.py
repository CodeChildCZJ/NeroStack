# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hardware-independent NERO wire and policy contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

NERO_CAMERA_NAMES = ("cam_high", "cam_wrist")
NERO_STATUS_KEYS = ("episode_id", "take_action_cnt", "lifecycle")
CAPABILITY_SCHEMA = "nero.rpent.capabilities.v1"
LOOM_ENV_EXTENSION = "nero.loom.env.v1"


@dataclass(frozen=True)
class NeroModelSpec:
    """Model and executor dimensions fixed by the trained NERO policy."""

    policy_name: str = "pi05_nero_joint"
    camera_order: tuple[str, ...] = NERO_CAMERA_NAMES
    state_layout: str = "qpos8"
    action_layout: str = "qpos8"
    action_horizon: int = 10
    use_length: int = 8
    control_hz: int = 30


MODEL_SPEC = NeroModelSpec()


def env_runtime_contract(
    *,
    task_id: str,
    seed: int = 0,
    max_episode_steps: int = 1000,
    control_hz: float = MODEL_SPEC.control_hz,
) -> dict[str, Any]:
    """Return the exact metadata required from the realstack Env endpoint."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id must be a non-empty string")
    if type(max_episode_steps) is not int or max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be a positive integer")
    if not np.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("control_hz must be finite and positive")
    return {
        "runtime": "nero_real_env",
        "task_id": task_id,
        "seed": int(seed),
        "seed_mode": "label_only",
        "schema_version": "nero.rpent.v1",
        "action_layouts": ["qpos8"],
        "execution": {
            "reset": True,
            "step": True,
            "chunk_step": True,
            "action_layouts": ["qpos8"],
            "chunk_step_all_frames": True,
            "step_limit": max_episode_steps,
            "control_hz": float(control_hz),
            "model_horizon": MODEL_SPEC.action_horizon,
            "execution_horizon": MODEL_SPEC.use_length,
        },
        "extensions": {
            "render_camera": {
                "camera_names": list(NERO_CAMERA_NAMES),
                "metric_depth": True,
            },
            "get_camera_meta": True,
            "get_task_language": True,
            "plan_arm_path": False,
            "observe": True,
            "request_stop": True,
            "capabilities": {
                "schema": CAPABILITY_SCHEMA,
                "dynamic_method": "robot.capabilities",
            },
            "lease_fencing": True,
            "idempotency": True,
            "loom_events": "nero.loom.event.v1",
        },
    }


def validate_actions(actions: Any, *, action_type: str = "qpos") -> np.ndarray:
    """Validate absolute qpos8 actions without clipping model output."""
    if action_type != "qpos":
        raise ValueError(
            "NERO accepts only absolute qpos8 actions (action_type='qpos')"
        )
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim == 1:
        array = array[None]
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] != 8:
        raise ValueError(f"NERO actions must be [N,8], N >= 1; got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("NERO actions must be finite")
    if np.any((array[:, 7] < 0.0) | (array[:, 7] > 1.0)):
        raise ValueError("NERO gripper must be in [0,1], where 0=closed and 1=open")
    return array


def validate_model_actions(actions: Any) -> np.ndarray:
    """Require the complete 10x8 output before any execution may begin."""
    array = validate_actions(actions)
    expected = (MODEL_SPEC.action_horizon, 8)
    if array.shape != expected:
        raise ValueError(
            f"NERO VLA output must have shape {expected}; got {array.shape}"
        )
    return array
