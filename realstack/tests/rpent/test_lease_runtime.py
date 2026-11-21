import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.rpent.contracts import MutationContext, ResetMode, ResetRequest
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.lease import LeaseManager
from realstack.rpent.policy_adapter import PolicyIntentAdapter
from realstack.rpent.capabilities import CalibrationState, CapabilityResolver, CapabilityState, CapabilityStatus, HealthState, nero_capability_contracts
from realstack.rpent.runtime import RPentRuntime


def _capabilities():
    resolver = CapabilityResolver(nero_capability_contracts())
    statuses = {c.capability_id: CapabilityStatus(c.capability_id, CapabilityState.AVAILABLE, calibration=CalibrationState.VALID if c.required_calibrations else CalibrationState.NOT_REQUIRED, health=HealthState.HEALTHY) for c in nero_capability_contracts()}
    return resolver.resolve(statuses, revision=1, captured_at_monotonic_s=1.0)


def _mutation(lease, revision, key="key", deadline=20.0):
    return MutationContext(lease.session_id, lease.fencing_token, "request", key, revision, deadline)


def test_old_fencing_token_never_regains_control():
    clock = FakeClock()
    holds = []
    manager = LeaseManager(clock, default_ttl_s=1.0, on_revoke=lambda session, reason: holds.append(session))
    old = manager.acquire("owner-a", "session-a")
    clock.advance(1.1)
    assert manager.active is None and holds == ["session-a"]
    new = manager.acquire("owner-b", "session-b")
    with pytest.raises(RPentError) as raised:
        manager.validate(_mutation(old, 0), env_revision=0)
    assert raised.value.code in (ErrorCode.STALE_FENCING_TOKEN, ErrorCode.LEASE_EXPIRED)
    manager.validate(_mutation(new, 0), env_revision=0)


def test_idempotent_retry_returns_result_and_conflicting_payload_is_rejected():
    clock = FakeClock()
    manager = LeaseManager(clock)
    lease = manager.acquire("owner", "session")
    mutation = _mutation(lease, 0)
    calls = []
    first = manager.execute_mutation(mutation, {"q": [1]}, env_revision=0, operation=lambda: calls.append(1) or {"ok": 1})
    second = manager.execute_mutation(mutation, {"q": [1]}, env_revision=1, operation=lambda: calls.append(2))
    assert first == second == {"ok": 1} and calls == [1]
    with pytest.raises(RPentError) as raised:
        manager.execute_mutation(mutation, {"q": [2]}, env_revision=1, operation=lambda: None)
    assert raised.value.code is ErrorCode.DUPLICATE_REQUEST_CONFLICT


def test_stale_revision_and_deadline_are_rejected():
    clock = FakeClock(5.0)
    manager = LeaseManager(clock)
    lease = manager.acquire("owner", "session")
    with pytest.raises(RPentError) as raised:
        manager.validate(_mutation(lease, 2), env_revision=3)
    assert raised.value.code is ErrorCode.STALE_REVISION
    with pytest.raises(RPentError) as raised:
        manager.validate(_mutation(lease, 3, deadline=4.0), env_revision=3)
    assert raised.value.code is ErrorCode.LEASE_EXPIRED


def test_takeover_and_handback_invalidate_old_policy_chunk():
    submitted = []
    cancelled = []
    adapter = PolicyIntentAdapter(lambda chunk, token: submitted.append((chunk, token)) or "accepted", cancelled.append)
    chunk = adapter.from_model_actions(np.zeros((10, 8)), action_id="a")
    token, result = adapter.submit(chunk)
    assert result == "accepted"
    adapter.on_takeover()
    with pytest.raises(RPentError):
        adapter.assert_current(token)
    adapter.on_handback()
    assert cancelled == ["takeover", "handback_requires_fresh_chunk"]


def test_runtime_reset_is_operator_gated_and_lease_expiry_holds():
    clock = FakeClock()
    holds = []
    adapter = PolicyIntentAdapter(lambda chunk, token: "ok", lambda reason: holds.append("cancel:" + reason))
    runtime = RPentRuntime(clock, adapter, holds.append, lambda: "home", lambda: "recover", _capabilities)
    lease = runtime.acquire("owner", "session")
    mutation = _mutation(lease, runtime.state.revision)
    with pytest.raises(RPentError) as raised:
        runtime.reset(mutation, ResetRequest(ResetMode.HOME))
    assert raised.value.code is ErrorCode.NEEDS_OPERATOR
    result = runtime.reset(mutation, ResetRequest(ResetMode.HOME, operator_ack_id=runtime.operator_gate.issue(operator_id="operator", session_id="session", mode=ResetMode.HOME, ttl_s=10.0).receipt_id))
    assert result == "home"
    with pytest.raises(RPentError) as raised:
        runtime.reset(mutation, ResetRequest(ResetMode.HOME, operator_ack_id="used"))
    assert raised.value.code is ErrorCode.DUPLICATE_REQUEST_CONFLICT


def test_zero_ttl_is_rejected_and_exact_expiry_is_expired():
    clock = FakeClock()
    manager = LeaseManager(clock, default_ttl_s=1.0)
    with pytest.raises(RPentError):
        manager.acquire("owner", "bad", ttl_s=0.0)
    manager.acquire("owner", "session")
    clock.advance(1.0)
    assert manager.active is None
