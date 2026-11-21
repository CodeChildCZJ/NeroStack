"""Offline checks that Loom primitives retain lease and intent authority."""
from dataclasses import replace
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.rpent.capabilities import CapabilitySnapshot, CapabilityStatus, CapabilityState, HealthState
from realstack.rpent.contracts import AbsoluteJointChunk, EnvLifecycle, MutationContext, ResetMode, ResetRequest
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.loom import LoomNeroEnvFacade, LOOM_ENV_EXTENSION
from realstack.rpent.policy_adapter import PolicyIntentAdapter
from realstack.rpent.runtime import RPentRuntime


@pytest.fixture
def rig():
    clock = FakeClock()
    submitted, holds = [], []
    capability = CapabilityStatus("control.cartesian", CapabilityState.AVAILABLE, health=HealthState.HEALTHY)
    caps = CapabilitySnapshot(1, 0.0, {"control.cartesian": capability, "control.gripper": replace(capability, capability_id="control.gripper")})
    adapter = PolicyIntentAdapter(lambda chunk, token: submitted.append(chunk) or chunk, lambda reason: None)
    runtime = RPentRuntime(clock, adapter, holds.append, lambda: None, lambda: None, lambda: caps)
    lease = runtime.acquire("owner", "session", ttl_s=5.0)
    context = MutationContext("session", lease.fencing_token, "episode", "reset", runtime.state.revision, 20.0)
    runtime.reset(context, ResetRequest(ResetMode.LOGICAL))
    context = replace(context, request_id="move", idempotency_key="move", expected_env_revision=runtime.state.revision)
    return SimpleNamespace(runtime=runtime, lease=lease, mutation=context, submitted=submitted, holds=holds, clock=clock)


def run(rig, operation, **overrides):
    options = dict(
        method="move_delta", arguments={"delta_xyz": [0.01, 0, 0]},
        expected_episode_id="episode", capability="control.cartesian", operation=operation,
    )
    options.update(overrides)
    return rig.runtime.execute_primitive(rig.mutation, **options)


def chunk():
    return AbsoluteJointChunk(np.zeros((2, 7)), np.zeros(2), action_id="waypoint")


def test_idempotent_retry_never_executes_twice_or_double_counts(rig):
    calls = []

    def operation(guard):
        calls.append(1)
        assert guard.authorized() is None
        assert guard.deadline_monotonic_s == rig.mutation.deadline_monotonic_s
        guard.submit(chunk())
        return {"ok": True, "executed_ticks": 2}

    first = run(rig, operation)
    assert run(rig, operation) == first
    assert len(rig.submitted) == len(calls) == 1
    assert first["executed_ticks"] == 2
    assert rig.runtime.state.episode_step == 2
    with pytest.raises(RPentError) as conflict:
        run(rig, operation, method="rotate_delta")
    assert conflict.value.code is ErrorCode.DUPLICATE_REQUEST_CONFLICT


@pytest.mark.parametrize("field,value,code", [
    ("fencing_token", 99, ErrorCode.STALE_FENCING_TOKEN),
    ("expected_env_revision", 0, ErrorCode.STALE_REVISION),
    ("deadline_monotonic_s", -1.0, ErrorCode.LEASE_EXPIRED),
])
def test_invalid_authority_never_calls_backend(rig, field, value, code):
    rig.mutation = replace(rig.mutation, **{field: value})
    with pytest.raises(RPentError) as raised:
        run(rig, lambda control: pytest.fail("backend must not run"))
    assert raised.value.code is code and not rig.submitted


def test_wrong_episode_and_missing_capability_never_call_backend(rig):
    for kwargs, code in [
        ({"expected_episode_id": "another"}, ErrorCode.STALE_REVISION),
        ({"capability": "missing"}, ErrorCode.CAPABILITY_UNAVAILABLE),
    ]:
        with pytest.raises(RPentError) as raised:
            run(rig, lambda control: pytest.fail("backend must not run"), **kwargs)
        assert raised.value.code is code


def test_lease_expiry_during_planning_rejects_before_first_chunk(rig):
    def operation(guard):
        rig.clock.advance(5.1)
        assert guard.authorized() == "lease_lost"
        return {"ok": False, "executed_ticks": 0}

    result = run(rig, operation)
    assert not result["ok"] and result["authority_lost"] == "lease_lost"
    assert not rig.submitted and rig.runtime.state.lifecycle is EnvLifecycle.HOLD


def test_stop_does_not_wait_for_planning_and_invalidates_the_next_chunk(rig):
    entered, resume = threading.Event(), threading.Event()
    results = []

    def operation(guard):
        entered.set()
        assert resume.wait(3.0)
        assert guard.authorized() == "authority_changed"
        return {"ok": False, "executed_ticks": 0}

    def worker():
        results.append(run(rig, operation))

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(3.0)
        rig.runtime.request_stop(replace(rig.mutation, idempotency_key="stop", request_id="stop"))
    finally:
        resume.set()
        thread.join(3.0)
    assert not thread.is_alive() and results
    assert results[0]["authority_lost"] == "authority_changed" and not results[0]["ok"]
    assert not rig.submitted and rig.runtime.state.lifecycle is EnvLifecycle.HOLD


def test_completed_call_control_cannot_be_reused(rig):
    controls = []
    run(rig, lambda guard: controls.append(guard) or {"ok": False, "executed_ticks": 0})
    assert controls[0].authorized() == "authority_changed"
    with pytest.raises(RPentError, match="closed"):
        controls[0].submit(chunk())
    assert not rig.submitted


def test_stop_during_backend_cannot_be_overwritten_by_running(rig):
    def operation(guard):
        guard.submit(chunk())
        rig.runtime.hold("stop during backend")
        return {"ok": True, "executed_ticks": 1, "final_tcp_pose": [1, 2, 3, 0, 0, 0, 1]}

    result = run(rig, operation)
    assert not result["ok"] and result["authority_lost"] == "authority_changed"
    assert result["final_tcp_pose"] == [1, 2, 3, 0, 0, 0, 1]
    assert rig.runtime.state.episode_step == 1
    assert rig.runtime.state.lifecycle is EnvLifecycle.HOLD


@pytest.mark.parametrize("count", [-1, None, True])
def test_invalid_backend_receipt_requests_hold(rig, count):
    with pytest.raises(RPentError) as raised:
        run(rig, lambda guard: {"ok": True, "executed_ticks": count})
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH
    assert rig.runtime.state.lifecycle is EnvLifecycle.HOLD


def test_release_during_resolution_counts_execution_but_never_returns_success(rig):
    def operation(guard):
        guard.submit(chunk())
        rig.runtime.release("session", rig.lease.fencing_token)
        return {"ok": True, "executed_ticks": 1}

    result = run(rig, operation)
    assert not result["ok"] and result["authority_lost"] == "lease_lost"
    assert rig.runtime.state.episode_step == 1
    assert rig.runtime.state.lifecycle is EnvLifecycle.HOLD


def test_generation_change_between_check_and_submit_cannot_queue_an_old_intent(rig):
    original = rig.runtime.adapter.submit

    def race(chunk, **kwargs):
        rig.runtime.hold("stop between check and submit")
        return original(chunk, **kwargs)

    rig.runtime.adapter.submit = race
    with pytest.raises(RPentError) as raised:
        run(rig, lambda guard: guard.submit(chunk()))
    assert raised.value.code is ErrorCode.ACTION_REJECTED
    assert not rig.submitted
    assert rig.runtime.state.lifecycle is EnvLifecycle.HOLD


@pytest.mark.parametrize("change,code", [
    ("lease_elapsed", ErrorCode.LEASE_EXPIRED),
    ("lease_polled", ErrorCode.ACTION_REJECTED),
    ("capability_revoked", ErrorCode.CAPABILITY_UNAVAILABLE),
    ("episode_changed", ErrorCode.STALE_REVISION),
])
def test_admission_rechecks_authority_inside_the_submission_lock(rig, change, code):
    original = rig.runtime.adapter.submit

    def race(value, **kwargs):
        if change.startswith("lease_"):
            rig.clock.advance(5.1)
            if change == "lease_polled":
                rig.runtime.control_tick()
        elif change == "capability_revoked":
            rig.runtime.get_capabilities = lambda: CapabilitySnapshot(2, 0.0, {})
        else:
            rig.runtime.state = replace(rig.runtime.state, episode_id="replacement")
        return original(value, **kwargs)

    rig.runtime.adapter.submit = race
    with pytest.raises(RPentError) as raised:
        run(rig, lambda guard: guard.submit(chunk()))
    assert raised.value.code is code
    assert not rig.submitted and rig.runtime.state.lifecycle is EnvLifecycle.HOLD


def test_release_cannot_clear_ownership_during_the_queue_commit(rig):
    entered, finish_queue, release_started, released = (threading.Event() for _ in range(4))
    results, errors = [], []

    def enqueue(value, token):
        entered.set()
        assert finish_queue.wait(3.0)
        rig.submitted.append(value)
        return value

    def operation(guard):
        guard.submit(chunk())
        return {"ok": True, "executed_ticks": 2}

    def execute():
        try:
            results.append(run(rig, operation))
        except BaseException as error:
            errors.append(error)

    def release():
        release_started.set()
        rig.runtime.release("session", rig.lease.fencing_token)
        released.set()

    rig.runtime.adapter._submit_chunk = enqueue
    worker = threading.Thread(target=execute)
    revoker = threading.Thread(target=release)
    worker.start()
    try:
        assert entered.wait(3.0)
        revoker.start()
        assert release_started.wait(3.0)
        assert not released.wait(0.05)
    finally:
        finish_queue.set()
        worker.join(3.0)
        if revoker.ident is not None:
            revoker.join(3.0)
    assert not worker.is_alive() and not revoker.is_alive()
    assert released.is_set() and results and not errors
    assert len(rig.submitted) == 1 and rig.runtime.state.lifecycle is EnvLifecycle.HOLD


def test_unknown_count_is_preserved_and_all_motion_is_blocked_until_reset(rig):
    def operation(guard):
        guard.submit(chunk())
        return {"ok": False, "executed_ticks": None, "executed_ticks_unknown_reason": "receipts_gap", "stop_reason": "receipts_dropped"}

    result = run(rig, operation)
    assert result["executed_ticks"] is None and result["stop_reason"] == "receipts_dropped"
    assert result["episode_step_known"] is False
    assert rig.runtime.state.episode_step_known is False
    rig.mutation = replace(rig.mutation, request_id="next", idempotency_key="next", expected_env_revision=rig.runtime.state.revision)
    with pytest.raises(RPentError, match="unknown; reset required"):
        rig.runtime.step(rig.mutation, chunk())
    rig.runtime.reset(rig.mutation, ResetRequest(ResetMode.LOGICAL))
    assert rig.runtime.state.episode_step_known and rig.runtime.state.episode_step == 0


def test_unexpected_exception_after_submission_marks_count_unknown(rig):
    def operation(guard):
        guard.submit(chunk())
        raise RuntimeError("receipt worker failed")

    with pytest.raises(RuntimeError):
        run(rig, operation)
    assert rig.runtime.state.episode_step_known is False
    assert rig.runtime.state.lifecycle is EnvLifecycle.HOLD


def test_backend_cannot_claim_more_execution_than_submitted(rig):
    with pytest.raises(RPentError) as raised:
        run(rig, lambda guard: {"ok": True, "executed_ticks": 1})
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH


def facade(rig, backend=None, artifact_builder=None):
    return LoomNeroEnvFacade(
        None, rig.runtime, None, lambda: rig.mutation, lambda: "pick", lambda name: {},
        lambda name, depth: None, lambda state: None, lambda submission, all_frames: None,
        {"extensions": {}}, arm_backend=backend, artifact_builder=artifact_builder,
    )


def test_unconfigured_facade_advertises_protocol_but_never_claims_motion(rig):
    env = facade(rig)
    assert env.get_env_meta()["extensions"]["loom_nero"] == LOOM_ENV_EXTENSION
    result = env.move_delta([0, 0, 0], expected_episode_id="episode")
    assert result["state"] == "UNAVAILABLE" and not result["ok"]
    assert not rig.submitted


@pytest.mark.parametrize("missing_view", [False, True])
@pytest.mark.parametrize("configured", [False, True])
def test_loom_facade_packages_the_same_checked_camera_views(rig, missing_view, configured):
    from realstack.perception.nero_loom_geometry import loom_observation_artifacts
    from realstack.tests.test_nero_loom_geometry import views_for

    views = views_for()
    frames = {name: view["rgb"] for name, view in views.items()}
    if missing_view:
        views.pop("cam_wrist")
    env = facade(rig, artifact_builder=loom_observation_artifacts if configured else None)
    env.state_builder = SimpleNamespace(build=lambda: None)
    env.observation_mapper = lambda state: ({
        "frames": frames, "views": views, "state": {"joint_position": [0.0] * 8}, "snapshot_id": "fixed-views",
        "loom_artifacts": {"stale.png": "must not survive"},
    }, {})
    observation, info = env.observe()
    if not configured or missing_view:
        assert "loom_artifacts" not in observation
        assert info["loom_artifacts_state"]["state"] == "UNAVAILABLE"
        assert info["loom_artifacts_state"]["reason"] == (
            "complete_camera_views_missing" if configured else "loom_artifact_builder_not_configured"
        )
    else:
        artifacts = observation["loom_artifacts"]
        assert set(artifacts) == {"cam_high.png", "cam_wrist.png", "cam_high_depth.npy", "cam_wrist_depth.npy", "camera_meta.json"}
        assert np.array_equal(artifacts["cam_wrist.png"], views["cam_wrist"]["rgb"])
        assert np.array_equal(artifacts["cam_high_depth.npy"], views["cam_high"]["depth"], equal_nan=True)
        assert info["loom_artifacts_state"]["state"] == "OK"


@pytest.mark.parametrize("failure", ["bad_view", "bad_return"])
def test_visual_artifact_failure_keeps_rgb_and_does_not_reuse_stale_artifacts(rig, failure):
    from realstack.perception.nero_loom_geometry import loom_observation_artifacts
    from realstack.tests.test_nero_loom_geometry import views_for

    views = views_for()
    frames = {name: view["rgb"] for name, view in views.items()}
    if failure == "bad_view":
        views["cam_wrist"].pop("depth")
    builder = loom_observation_artifacts if failure == "bad_view" else lambda checked: None
    env = facade(rig, artifact_builder=builder)
    env.state_builder = SimpleNamespace(build=lambda: None)
    env.observation_mapper = lambda state: ({
        "frames": frames, "views": views, "state": {"joint_position": [0.0] * 8},
        "snapshot_id": "invalid-geometry", "loom_artifacts": {"stale.png": "old"},
    }, {})
    observation, info = env.observe()
    assert observation["frames"] is frames and "loom_artifacts" not in observation
    assert info["loom_artifacts_state"]["state"] == "UNAVAILABLE"
    error_type = "KeyError" if failure == "bad_view" else "TypeError"
    assert info["loom_artifacts_state"]["reason"] == f"loom_artifact_builder_failed:{error_type}"


def test_stop_is_accepted_after_release_and_never_clears_a_fault(rig):
    env = facade(rig)
    rig.runtime.release("session", rig.lease.fencing_token)
    assert env.request_stop(mutation={"invalid": "expired owner"}) == {
        "stop_requested": True, "hold_confirmed": False
    }
    rig.runtime.fault("hardware fault")
    env.request_stop()
    assert rig.runtime.state.lifecycle is EnvLifecycle.FAULT


def test_other_motion_is_rejected_busy_while_one_call_is_active(rig):
    def operation(guard):
        second = replace(rig.mutation, idempotency_key="second", request_id="second")
        with pytest.raises(RPentError) as raised:
            rig.runtime.execute_primitive(
                second, method="set_gripper", arguments={"open": True},
                expected_episode_id="episode", capability="control.gripper",
                operation=lambda guard: pytest.fail("second backend must not run"),
            )
        assert raised.value.code is ErrorCode.RESOURCE_BUSY
        return {"ok": False, "executed_ticks": 0}

    run(rig, operation)


@pytest.mark.parametrize("method,kwargs", [
    ("move_delta", {"delta_xyz": [float("nan"), 0, 0]}),
    ("move_delta", {"delta_xyz": [0, 0, 0], "frame": "eef"}),
    ("rotate_delta", {"delta_rpy": [0, 0, 0], "frame": "eef"}),
    ("set_gripper", {"open": 1}),
])
def test_facade_rejects_malformed_motion_before_backend(rig, method, kwargs):
    with pytest.raises(RPentError) as raised:
        getattr(facade(rig), method)(**kwargs, expected_episode_id="episode")
    assert raised.value.code is ErrorCode.INVALID_ARGUMENT
    assert not rig.submitted


@pytest.mark.parametrize("explicit", [False, True])
def test_rotation_base_frame_is_forwarded_to_the_backend(rig, explicit):
    calls = []

    def rotate(delta_rpy, *, frame, guard):
        assert frame == "base"
        calls.append(list(delta_rpy))
        return {"ok": True, "executed_ticks": 0}

    env = facade(rig, SimpleNamespace(clock=rig.clock, rotate_delta=rotate))
    kwargs = {"frame": "base"} if explicit else {}
    result = env.rotate_delta([0.1, 0.2, 0.3], expected_episode_id="episode", **kwargs)
    assert result["ok"] and calls == [[0.1, 0.2, 0.3]]
