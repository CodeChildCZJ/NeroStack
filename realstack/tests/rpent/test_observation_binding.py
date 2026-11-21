"""Exercise D28/D29 through the RPent facade and inference boundary offline."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from realstack.apps.rpent_observation import NeroRPentObservation
from realstack.core.clock import FakeClock
from realstack.rpent.contracts import EnvLifecycle
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.runtime import RuntimeState
from realstack.tests.test_rpent_observation import DepthCam, World

from .test_intent_source import _loop
from .test_http_transport import call, server_for
from .test_upstream_facade_rpc import _composition


def _observation_ports(*, gripper_m=0.09):
    world = World(gripper_m=gripper_m)
    loop, _, _ = _loop()
    loop.clock = world
    loop.parts.hub = SimpleNamespace(snapshot=lambda tick: world.snapshot())
    loop._tick(0, loop.dt, world.now())

    def advance(seconds):
        tick = int(round((world.now() - 100.0) * 30)) + 1
        world.t = 100.0 + tick * (1.0 / 30.0)
        loop._tick(tick, loop.dt, world.now())

    port = NeroRPentObservation(
        loop=loop,
        clock=world,
        depth_cameras={
            "high": DepthCam(world, "high", "CHADB420053"),
            "wrist": DepthCam(world, "wrist", "CH2SA33006E"),
        },
        calibration=lambda kind: None,
        serials={"high": "CHADB420053", "wrist": "CH2SA33006E"},
        mapper_options={"sleep": advance, "wait_timeout_s": 0.1},
    )
    return port, loop, world


def test_mapper_binds_to_real_control_loop_cache_and_facade_episode_state():
    port, loop, world = _observation_ports()
    composition = _composition()
    composition.facade.observation_mapper = port.observe
    composition.runtime.state = RuntimeState(4, EnvLifecycle.READY, "episode-4", 7)
    obs, info = composition.facade.observe()

    assert np.array_equal(obs["frames"]["cam_high"], world.rgb["high"])
    assert obs["state"]["joint_position"][7] == 1.0
    assert info["gripper_opening_m"] == pytest.approx(0.09)
    assert info["episode_status"] == {
        "episode_id": "episode-4", "take_action_cnt": 7, "take_action_cnt_known": True, "lifecycle": "READY"
    }
    assert info["env_revision"] == 4
    assert info["robot_state"]["eef_pose"] is None
    assert info["sensing"]["qpos_after_found"]
    assert loop.latest_snapshot().arm.value.gripper == pytest.approx(0.09)
    for camera in ("cam_high", "cam_wrist"):
        metadata = port.camera_meta(camera)
        assert metadata["projection_valid"] is False
        expected_limitation = "q_history source not configured" if camera == "cam_wrist" else "missing_or_invalid"
        assert expected_limitation in metadata["projection_limitation"]
        assert port.render_camera(camera).shape == (480, 640, 3)
        assert port.render_camera(camera, True).dtype == np.float32


def test_inference_rejects_frozen_loop_cache_instead_of_freshening_old_rgb():
    port, loop, world = _observation_ports()
    fresh = port.capture_inference()
    assert fresh["fresh"] is True
    assert fresh["observation_ref"] == fresh["snapshot_id"]
    assert fresh["sequence"] == loop.latest_snapshot().arm.seq

    snapshot = loop.latest_snapshot()
    world.sleep(2.0)
    port._mapper._sleep = world.sleep
    stale = port.capture_inference()

    assert stale["fresh"] is False
    assert loop.latest_snapshot() is snapshot
    assert stale["sequence"] == fresh["sequence"]
    assert stale["snapshot_id"] == fresh["snapshot_id"]
    assert np.isnan(stale["views"]["cam_high"]["depth"]).all()


@pytest.mark.parametrize("camera", ["high", "wrist"])
def test_inference_honors_hub_camera_fault_even_when_timestamps_are_recent(camera):
    port, loop, world = _observation_ports()
    loop.parts.hub.snapshot = lambda tick: replace(
        world.snapshot(), stale={"high": camera == "high", "wrist": camera == "wrist"}
    )

    observation = port.capture_inference()

    assert world.now() - loop.latest_snapshot().arm.t_capture < 1.0
    assert observation["fresh"] is False


def test_observation_requires_loop_snapshot_and_matching_clock():
    loop, _, _ = _loop()
    with pytest.raises(ValueError, match="control-loop clock"):
        NeroRPentObservation(
            loop=loop, clock=FakeClock(), depth_cameras={},
            calibration=lambda kind: None, serials={},
        )
    port = NeroRPentObservation(
        loop=loop, clock=loop.clock, depth_cameras={},
        calibration=lambda kind: None, serials={},
    )
    with pytest.raises(RPentError) as missing:
        port.capture_inference()
    assert missing.value.code is ErrorCode.OBSERVATION_STALE


def test_measured_gripper_retains_opening_above_training_range():
    composition = _composition()
    provider = composition.state_builder.provider
    view = replace(provider.capture_runtime_view(), gripper_opening_m=0.099)
    provider.capture_runtime_view = lambda: view
    composition.runtime.state = RuntimeState(3, EnvLifecycle.READY, "episode-3", 2)

    assert composition.state_builder.build().gripper_opening_m == 0.099
    obs, info = composition.facade.read_control_state()
    assert obs["state"]["joint_position"][7] == 1.0
    assert info["gripper_opening_m"] == 0.099
    assert info["env_revision"] == 3
    assert info["episode_status"]["episode_id"] == "episode-3"
    assert info["episode_status"]["take_action_cnt"] == 2


def test_actual_observation_survives_http_with_unavailable_geometry_nan_arrays():
    port, _, _ = _observation_ports()
    composition = _composition()
    composition.facade.observation_mapper = port.observe
    with server_for(composition.facade) as url:
        response = call(url, "env.observe", timeout=5.0)
    assert response["ok"] is True
    obs, info = response["result"]
    assert obs["frames"]["cam_high"].dtype == np.uint8
    assert obs["views"]["cam_high"]["depth"].dtype == np.float32
    assert np.isnan(obs["views"]["cam_high"]["camera_meta"]["cam2world_cv"]).all()
    assert not obs["views"]["cam_high"]["camera_meta"]["projection_valid"]
    assert info["gripper_opening_m"] == pytest.approx(0.09)
    assert info["episode_status"]["take_action_cnt"] == 0


@pytest.mark.parametrize("opening", [-0.001, float("nan"), float("inf")])
def test_measured_gripper_still_rejects_invalid_values(opening):
    composition = _composition()
    provider = composition.state_builder.provider
    view = replace(provider.capture_runtime_view(), gripper_opening_m=opening)
    provider.capture_runtime_view = lambda: view
    with pytest.raises(RPentError) as rejected:
        composition.state_builder.build()
    assert rejected.value.code is ErrorCode.SCHEMA_MISMATCH
