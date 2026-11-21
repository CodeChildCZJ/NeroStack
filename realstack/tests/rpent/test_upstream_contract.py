import numpy as np
import pytest

from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.robot_spec import nero_robot_spec
from realstack.rpent.upstream import (
    _validate_gym_result,
    _validate_observation_pair,
    nero_action_spec,
    nero_env_runtime_contract,
)


JOINT_LIMITS_RAD = tuple((float(lo), float(hi)) for lo, hi in np.deg2rad([
    [-157.0, 157.0], [-100.5, 104.2], [-160.7, 160.0], [-60.0, 126.0],
    [-160.7, 160.0], [-43.5, 55.0], [-97.4, 98.1],
]))


def _obs(snapshot_id="env:1"):
    return {
        "frames": {"cam_high": np.zeros((480, 640, 3), dtype=np.uint8)},
        "state": {"joint_position": np.zeros(8, dtype=np.float64)},
        "views": {},
        "snapshot_id": snapshot_id,
    }


def _info(requested=1, executed=1):
    return {
        "episode_status": {"episode_id": "episode", "take_action_cnt": executed},
        "robot_state": {"qpos": np.zeros(8, dtype=np.float64), "eef_pose": None, "world_frame": "nero_base"},
        "commanded_qpos": None,
        "requested_actions": requested,
        "executed_actions": executed,
        "per_step": [],
        "stop_requested": False,
    }


def test_env_meta_is_exact_stable_contract_for_client_equality_check():
    meta = nero_env_runtime_contract(
        nero_robot_spec(joint_limits_rad=JOINT_LIMITS_RAD), task_id="pick_blue_block", seed=7, max_episode_steps=200
    )
    assert meta == {
        "runtime": "nero_real_env",
        "task_id": "pick_blue_block",
        "seed": 7,
        "seed_mode": "label_only",
        "schema_version": "nero.rpent.v1",
        "action_layouts": ["qpos8"],
        "execution": {
            "reset": True,
            "step": True,
            "chunk_step": True,
            "action_layouts": ["qpos8"],
            "chunk_step_all_frames": True,
            "step_limit": 200,
            "control_hz": 30.0,
            "model_horizon": 10,
            "execution_horizon": 8,
        },
        "extensions": {
            "render_camera": {
                "camera_names": ["cam_high", "cam_wrist"],
                "metric_depth": True,
            },
            "get_camera_meta": True,
            "get_task_language": True,
            "plan_arm_path": False,
            "observe": True,
            "request_stop": True,
            "capabilities": {
                "schema": "nero.rpent.capabilities.v1",
                "dynamic_method": "robot.capabilities",
            },
            "lease_fencing": True,
            "idempotency": True,
            "loom_events": "nero.loom.event.v1",
        },
    }


def test_action_spec_matches_upstream_box_action_spec_shape():
    spec = nero_action_spec(nero_robot_spec(joint_limits_rad=JOINT_LIMITS_RAD))["qpos"]
    assert set(spec) == {"description", "low", "high"}
    assert spec["low"] == [bounds[0] for bounds in JOINT_LIMITS_RAD] + [0.0]
    assert spec["high"] == [bounds[1] for bounds in JOINT_LIMITS_RAD] + [1.0]


def test_observe_contract_is_tuple_with_obs_info_and_qpos8():
    obs, info = _validate_observation_pair((_obs(), _info()))
    assert set(("frames", "state", "views", "snapshot_id")) <= set(obs)
    assert np.asarray(obs["state"]["joint_position"]).shape == (8,)
    assert info["robot_state"]["eef_pose"] is None
    bad = _obs()
    bad["state"]["joint_position"] = np.zeros(7)
    with pytest.raises(RPentError) as raised:
        _validate_observation_pair((bad, _info()))
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH


def test_chunk_step_contract_is_gym_five_tuple_and_all_frames_are_preserved():
    result = _validate_gym_result((_obs(), 0.0, False, False, _info(2, 2)), return_all_frames=False)
    assert len(result) == 5
    assert result[4]["requested_actions"] == result[4]["executed_actions"] == 2
    frames = [_obs("env:1"), _obs("env:2")]
    result = _validate_gym_result((frames, 1.0, True, False, _info(2, 2)), return_all_frames=True)
    assert result[0] == frames
    with pytest.raises(RPentError):
        _validate_gym_result((frames, 0.0, False, False, _info(2, 3)), return_all_frames=True)

def test_robot_spec_requires_active_realstack_joint_limits():
    with pytest.raises(ValueError, match="joint_limits_rad"):
        nero_robot_spec()
