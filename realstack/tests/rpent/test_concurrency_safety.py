import threading
import time

import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.rpent.capabilities import CalibrationState, CapabilityResolver, CapabilityState, CapabilityStatus, HealthState, nero_capability_contracts
from realstack.rpent.contracts import AbsoluteJointChunk, EnvLifecycle, MutationContext
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.lease import LeaseManager
from realstack.rpent.policy_adapter import PolicyIntentAdapter
from realstack.rpent.runtime import RPentRuntime, RuntimeState


def _caps():
    resolver = CapabilityResolver(nero_capability_contracts())
    statuses = {c.capability_id: CapabilityStatus(c.capability_id, CapabilityState.AVAILABLE, calibration=CalibrationState.VALID if c.required_calibrations else CalibrationState.NOT_REQUIRED, health=HealthState.HEALTHY) for c in nero_capability_contracts()}
    return resolver.resolve(statuses, revision=1, captured_at_monotonic_s=1.0)


def test_concurrent_same_idempotency_key_executes_operation_once():
    clock = FakeClock()
    manager = LeaseManager(clock)
    lease = manager.acquire("owner", "session")
    mutation = MutationContext("session", lease.fencing_token, "request", "same", 0, 100.0)
    started = threading.Event()
    release = threading.Event()
    calls = []
    results = []

    def operation():
        calls.append(1)
        started.set()
        release.wait(2.0)
        return "result"

    def invoke():
        results.append(manager.execute_mutation(mutation, {"x": 1}, env_revision=0, operation=operation))

    first = threading.Thread(target=invoke)
    second = threading.Thread(target=invoke)
    first.start()
    started.wait(1.0)
    second.start()
    time.sleep(0.05)
    release.set()
    first.join()
    second.join()
    assert calls == [1]
    assert results == ["result", "result"]


def test_release_and_tick_expiry_use_same_fail_safe_revoke_path():
    clock = FakeClock()
    holds = []
    cancelled = []
    adapter = PolicyIntentAdapter(lambda chunk, token: "accepted", cancelled.append)
    runtime = RPentRuntime(clock, adapter, holds.append, lambda: None, lambda: None, _caps)
    lease = runtime.acquire("owner", "session")
    runtime.release(lease.session_id, lease.fencing_token)
    assert runtime.state.lifecycle is EnvLifecycle.HOLD
    assert holds[-1].startswith("lease_released")
    lease = runtime.acquire("owner", "session-2")
    clock.advance(5.0)
    assert runtime.control_tick() is True
    assert holds[-1].startswith("lease_expired")
    assert cancelled[-1] == "hold"


def test_fault_and_hold_states_reject_motion_intent():
    clock = FakeClock()
    adapter = PolicyIntentAdapter(lambda chunk, token: "accepted", lambda reason: None)
    runtime = RPentRuntime(clock, adapter, lambda reason: None, lambda: None, lambda: None, _caps)
    lease = runtime.acquire("owner", "session")
    mutation = MutationContext("session", lease.fencing_token, "request", "key", runtime.state.revision, 100.0)
    chunk = AbsoluteJointChunk(np.zeros((1, 7)), np.zeros(1))
    runtime.state = RuntimeState(runtime.state.revision, EnvLifecycle.HOLD)
    with pytest.raises(RPentError) as raised:
        runtime.step(mutation, chunk)
    assert raised.value.code is ErrorCode.INVALID_STATE
    runtime.state = RuntimeState(runtime.state.revision, EnvLifecycle.FAULT)
    with pytest.raises(RPentError):
        runtime.step(mutation, chunk)
    with pytest.raises(RPentError):
        runtime.acquire("other", "other")


def test_vla_runtime_rejects_stale_fencing_before_observation_or_inference():
    from realstack.rpent.contracts import VLAActRequest
    from realstack.rpent.vla import VLAOrchestrator
    clock = FakeClock()
    calls = []
    adapter = PolicyIntentAdapter(lambda chunk, token: chunk, lambda reason: None)
    runtime = RPentRuntime(clock, adapter, lambda reason: None, lambda: None, lambda: None, _caps)
    lease = runtime.acquire("owner", "session")
    bad = MutationContext("session", lease.fencing_token + 1, "request", "key", runtime.state.revision, 100.0)
    orchestrator = VLAOrchestrator(clock, adapter, lambda: calls.append("capture") or {"fresh": True, "observation_ref": "obs"}, lambda *args: None, lambda *args: None, lambda _: True)
    with pytest.raises(RPentError) as raised:
        runtime.vla_act(VLAActRequest(bad, "task", "policy", 10, 10, 1.0, 10.0), orchestrator)
    assert raised.value.code is ErrorCode.STALE_FENCING_TOKEN
    assert calls == []

def test_generation_invalidation_between_validation_and_submit_rejects_chunk():
    submitted = []
    cancelled = []
    adapter = PolicyIntentAdapter(
        lambda chunk, token: submitted.append((chunk, token)) or "accepted",
        cancelled.append,
    )
    chunk = adapter.from_model_actions(np.zeros((1, 8)), action_id="race")
    generation_captured = threading.Event()
    continue_submit = threading.Event()
    failures = []

    def validated_then_submit():
        expected_generation = adapter.generation
        generation_captured.set()
        continue_submit.wait(1.0)
        try:
            adapter.submit(chunk, expected_generation=expected_generation)
        except RPentError as error:
            failures.append(error)

    worker = threading.Thread(target=validated_then_submit)
    worker.start()
    assert generation_captured.wait(1.0)
    adapter.on_hold()
    continue_submit.set()
    worker.join(1.0)

    assert not worker.is_alive()
    assert len(failures) == 1
    assert failures[0].code is ErrorCode.ACTION_REJECTED
    assert submitted == []
    assert cancelled == ["hold"]

def test_release_during_step_cancels_chunk_and_cannot_restore_running_state():
    clock = FakeClock()
    submitted = threading.Event()
    continue_submit = threading.Event()
    cancelled = []

    def submit(chunk, token):
        submitted.set()
        continue_submit.wait(1.0)
        return "accepted"

    adapter = PolicyIntentAdapter(submit, cancelled.append)
    runtime = RPentRuntime(clock, adapter, lambda reason: None, lambda: None, lambda: None, _caps)
    lease = runtime.acquire("owner", "session")
    mutation = MutationContext("session", lease.fencing_token, "request", "key", runtime.state.revision, 100.0)
    errors = []

    def invoke_step():
        try:
            runtime.step(mutation, AbsoluteJointChunk(np.zeros((1, 7)), np.zeros(1)))
        except RPentError as error:
            errors.append(error)

    worker = threading.Thread(target=invoke_step)
    worker.start()
    assert submitted.wait(1.0)
    runtime.release(lease.session_id, lease.fencing_token)
    continue_submit.set()
    worker.join(1.0)

    assert not worker.is_alive()
    assert errors and errors[0].code in (ErrorCode.LEASE_EXPIRED, ErrorCode.ACTION_REJECTED)
    assert runtime.state.lifecycle is EnvLifecycle.HOLD
    assert cancelled[-1] == "hold"


def test_stale_revision_cannot_slip_past_a_concurrent_state_transition():
    clock = FakeClock()
    submitted = []
    adapter = PolicyIntentAdapter(lambda chunk, token: submitted.append(chunk) or "accepted", lambda reason: None)
    runtime = RPentRuntime(clock, adapter, lambda reason: None, lambda: None, lambda: None, _caps)
    lease = runtime.acquire("owner", "session")
    stale_revision = runtime.state.revision
    runtime.handback()
    runtime.state = RuntimeState(runtime.state.revision, EnvLifecycle.ACQUIRED)
    mutation = MutationContext("session", lease.fencing_token, "request", "key", stale_revision, 100.0)

    with pytest.raises(RPentError) as raised:
        runtime.step(mutation, AbsoluteJointChunk(np.zeros((1, 7)), np.zeros(1)))
    assert raised.value.code is ErrorCode.STALE_REVISION
    assert submitted == []
