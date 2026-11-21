"""Optional real RPent Agent/client checks against the integrated local facade."""
import ast
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from realstack.rpent.defaults import conservative_nero_capabilities

from .test_http_transport import server_for
from .test_observation_binding import _observation_ports
from .test_upstream_facade_rpc import _composition


@pytest.fixture
def agent_api(monkeypatch):
    checkout = os.environ.get("RPENT_AGENT_CHECKOUT")
    if not checkout:
        pytest.skip("set RPENT_AGENT_CHECKOUT for cross-repository Agent integration")
    assert (Path(checkout) / "robots/nero/env_client.py").is_file()
    monkeypatch.syspath_prepend(checkout)
    # Explicit opt-in must fail on a missing dependency instead of silently skip.
    client = importlib.import_module("robots.nero.env_client")
    transport = importlib.import_module("rpent.utils.rpc.http_rpc")
    contracts = importlib.import_module("robots.nero.contracts")
    errors = importlib.import_module("rpent.utils.rpc.rpc_client")
    return SimpleNamespace(
        Client=client.NeroEnvClient,
        CapabilityUnavailable=client.CapabilityUnavailable,
        HttpClient=transport.HttpRpcClient,
        RpcError=errors.RpcError,
        metadata=contracts.env_runtime_contract,
    )


def _integrated_facade():
    ports, loop, world = _observation_ports()
    holds = []
    composition = _composition(clock=world, holds=holds)
    composition.runtime.get_capabilities = lambda: conservative_nero_capabilities(
        revision=composition.runtime.state.revision,
        captured_at_monotonic_s=world.now(),
    )
    composition.facade.observation_mapper = ports.observe
    composition.facade.camera_meta_provider = ports.camera_meta
    composition.facade.render_camera_provider = ports.render_camera
    return composition, loop, holds


def test_real_agent_observes_resets_and_releases_lease_over_http(agent_api):
    composition, loop, holds = _integrated_facade()
    expected = agent_api.metadata(task_id="pick_blue", max_episode_steps=100)
    with server_for(composition.facade) as url:
        rpc = agent_api.HttpClient(url, enable_sessions=False)
        client = agent_api.Client(rpc, expected_meta=expected, start_heartbeat=False)
        try:
            assert client.server_meta == expected
            obs, info = client.observe()
            assert obs["frames"]["cam_high"].dtype == np.uint8
            assert obs["state"]["joint_position"][7] == 1.0
            assert info["gripper_opening_m"] == pytest.approx(0.09)
            assert info["episode_status"]["lifecycle"] == "ACQUIRED"
            assert info["env_revision"] == composition.runtime.state.revision
            metadata = client.get_camera_meta("cam_wrist")
            assert metadata["projection_valid"] is False
            assert np.isnan(metadata["cam2world_cv"]).all()
            assert client.render_camera("cam_high", depth=True).dtype == np.float32
            with pytest.raises(agent_api.CapabilityUnavailable):
                client.plan_arm_path("arm", {"position": [0.0, 0.0, 0.0]})

            _, reset_info = client.reset(mode="LOGICAL")
            assert reset_info["episode_status"]["episode_id"]
            assert reset_info["episode_status"]["take_action_cnt"] == 0
            assert reset_info["episode_status"]["lifecycle"] == "READY"
            assert client.request_stop() == {
                "stop_requested": True, "hold_confirmed": False,
            }
        finally:
            client.close()
            rpc.close()
    assert composition.runtime.leases.active is None
    assert holds
    assert loop.latest_snapshot() is not None


def test_real_agent_transport_preserves_server_fencing_error(agent_api):
    composition, _, _ = _integrated_facade()
    with server_for(composition.facade) as url:
        rpc = agent_api.HttpClient(url, enable_sessions=False)
        client = agent_api.Client(
            rpc,
            expected_meta=agent_api.metadata(task_id="pick_blue", max_episode_steps=100),
            start_heartbeat=False,
        )
        try:
            lease = client.heartbeat()
            with pytest.raises(agent_api.RpcError) as raised:
                rpc.call("env.heartbeat", kwargs={
                    "session_id": lease["session_id"],
                    "fencing_token": lease["fencing_token"] + 1,
                })
            # The frozen upstream RpcError exposes method and message, not fields.
            assert raised.value.method == "env.heartbeat"
            payload = ast.literal_eval(str(raised.value).split(": ", 1)[1])
            assert payload["code"] == "STALE_FENCING_TOKEN"
            assert payload["details"] == {"active_fencing_token": lease["fencing_token"]}
            assert payload["retryable"] is False
            assert client.heartbeat()["fencing_token"] == lease["fencing_token"]
        finally:
            client.close()
            rpc.close()


def test_real_agent_rejects_metadata_mismatch_before_acquiring(agent_api):
    composition, _, holds = _integrated_facade()
    with server_for(composition.facade) as url:
        rpc = agent_api.HttpClient(url, enable_sessions=False)
        try:
            with pytest.raises(ValueError, match="env_meta mismatch"):
                agent_api.Client(
                    rpc,
                    expected_meta=agent_api.metadata(task_id="other", max_episode_steps=100),
                    start_heartbeat=False,
                )
        finally:
            rpc.close()
    assert composition.runtime.leases.active is None
    assert holds == []
