import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.rpent.capabilities import CalibrationState, CapabilityResolver, CapabilityState, CapabilityStatus, HealthState, nero_capability_contracts
from realstack.rpent.contracts import EnvLifecycle, MutationContext, ObservationDescriptor, VLAActRequest, VLAResultStatus
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.policy_adapter import PolicyIntentAdapter
from realstack.rpent.state_builder import RuntimeView, StateBuilder
from realstack.rpent.vla import VLAOrchestrator


class Immediate:
    def __init__(self, value=None, error=None): self.value, self.error, self.cancelled = value, error, False
    def result(self, timeout_s):
        if self.error:
            raise self.error
        return self.value
    def cancel(self): self.cancelled = True


def _snapshot():
    resolver = CapabilityResolver(nero_capability_contracts())
    statuses = {c.capability_id: CapabilityStatus(c.capability_id, CapabilityState.AVAILABLE, calibration=CalibrationState.VALID if c.required_calibrations else CalibrationState.NOT_REQUIRED, health=HealthState.HEALTHY) for c in nero_capability_contracts()}
    return resolver.resolve(statuses, revision=1, captured_at_monotonic_s=1.0)


class Provider:
    def __init__(self, observations):
        self.observations = observations

    def capture_runtime_view(self):
        return RuntimeView("env", "nero", 1, EnvLifecycle.READY, 1.0, (0.0,) * 7, None, 0.0, "RUNNING", "POLICY", self.observations, _snapshot())


def _obs(name, t, fresh=True):
    return ObservationDescriptor(name, t, t, 1, 0.0, fresh, (480, 640, 3), "uint8", color_order="RGB")


def test_state_builder_rejects_stale_and_unsynchronized_observations():
    builder = StateBuilder(Provider({"high": _obs("high", 1.0, False)}))
    with pytest.raises(RPentError) as raised:
        builder.build(require_fresh=("high",))
    assert raised.value.code is ErrorCode.OBSERVATION_STALE
    builder = StateBuilder(Provider({"high": _obs("high", 1.0), "wrist": _obs("wrist", 1.3)}), max_sensor_skew_s=0.1)
    with pytest.raises(RPentError) as raised:
        builder.build(require_synchronized=True)
    assert raised.value.code is ErrorCode.OBSERVATION_UNSYNCED


def test_vla_orchestrator_obeys_budget_and_routes_through_adapter():
    clock = FakeClock()
    submissions = []
    adapter = PolicyIntentAdapter(lambda chunk, token: submissions.append(chunk) or chunk, lambda reason: None)
    orchestrator = VLAOrchestrator(
        clock,
        adapter,
        lambda: {"fresh": True, "observation_ref": "obs", "sequence": 1},
        lambda observation, prompt: Immediate(np.zeros((10, 8))),
        lambda chunk, remaining, deadline: Immediate({"status": "COMPLETED", "executed_ticks": len(chunk.positions_rad)}),
        lambda precondition: precondition == "HOME_START_REQUIRED",
    )
    mutation = MutationContext("session", 1, "req", "idem", 0, 100.0)
    result = orchestrator.run(VLAActRequest(mutation, "task", "policy", 12, 100, 1.0, 10.0))
    assert result.status is VLAResultStatus.COMPLETED
    assert result.executed_ticks == 12
    assert [len(chunk.positions_rad) for chunk in submissions] == [8, 4]


def test_vla_timeout_invalidates_pending_chunk_and_holds():
    clock = FakeClock()
    cancelled = []
    adapter = PolicyIntentAdapter(lambda chunk, token: chunk, cancelled.append)
    def timeout(*args):
        return Immediate(error=TimeoutError())
    orchestrator = VLAOrchestrator(clock, adapter, lambda: {"fresh": True, "observation_ref": "obs"}, timeout, lambda x, y, deadline: Immediate({}), lambda _: True)
    mutation = MutationContext("session", 1, "req", "idem", 0, 100.0)
    result = orchestrator.run(VLAActRequest(mutation, "task", "policy", 10, 10, 1.0, 10.0))
    assert result.status is VLAResultStatus.POLICY_TIMEOUT
    assert cancelled == ["hold"]


def test_vla_rejects_oversized_policy_output_before_budget_slice():
    clock = FakeClock()
    adapter = PolicyIntentAdapter(lambda chunk, token: chunk, lambda reason: None)
    orchestrator = VLAOrchestrator(clock, adapter, lambda: {"fresh": True, "observation_ref": "obs"}, lambda *args: Immediate(np.zeros((11, 8))), lambda x, y: {}, lambda _: True)
    mutation = MutationContext("session", 1, "req", "idem", 0, 100.0)
    with pytest.raises(RPentError) as raised:
        orchestrator.run(VLAActRequest(mutation, "task", "policy", 2, 2, 1.0, 10.0))
    assert raised.value.code is ErrorCode.INVALID_ARGUMENT


def test_vla_reports_takeover_instead_of_generic_action_error():
    clock = FakeClock()
    holder = {}
    def execute(chunk, remaining, deadline):
        holder["adapter"].on_takeover()
        return Immediate({"status": "COMPLETED", "executed_ticks": 0})
    adapter = PolicyIntentAdapter(lambda chunk, token: chunk, lambda reason: None)
    holder["adapter"] = adapter
    orchestrator = VLAOrchestrator(clock, adapter, lambda: {"fresh": True, "observation_ref": "obs"}, lambda *args: Immediate(np.zeros((10, 8))), execute, lambda _: True)
    mutation = MutationContext("session", 1, "req", "idem", 0, 100.0)
    result = orchestrator.run(VLAActRequest(mutation, "task", "policy", 10, 10, 1.0, 10.0))
    assert result.status is VLAResultStatus.TAKEN_OVER


def test_env_state_rejects_nonfinite_joint_and_revision_mismatch():
    view = Provider({"high": _obs("high", 1.0)}).capture_runtime_view()
    bad = RuntimeView(view.env_id, view.robot_id, 2, view.lifecycle, view.captured_at_monotonic_s, (float("nan"),) + (0.0,) * 6, None, 0.0, view.safety_state, view.control_source, view.observations, view.capability_snapshot)
    provider = Provider({})
    provider.capture_runtime_view = lambda: bad
    with pytest.raises(RPentError) as raised:
        StateBuilder(provider).build()
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH

def test_vla_uses_30_second_first_inference_timeout_then_configured_timeout():
    clock = FakeClock()
    observed_timeouts = []

    class RecordingImmediate(Immediate):
        def result(self, timeout_s):
            observed_timeouts.append(timeout_s)
            return self.value

    adapter = PolicyIntentAdapter(lambda chunk, token: chunk, lambda reason: None)
    orchestrator = VLAOrchestrator(
        clock,
        adapter,
        lambda: {"fresh": True, "observation_ref": "obs"},
        lambda *args: RecordingImmediate(np.zeros((10, 8))),
        lambda chunk, remaining, deadline: Immediate(
            {"status": "COMPLETED", "executed_ticks": len(chunk.positions_rad)}
        ),
        lambda _: True,
    )
    mutation = MutationContext("session", 1, "req", "idem", 0, 100.0)
    result = orchestrator.run(
        VLAActRequest(mutation, "task", "policy", 12, 20, 2.0, 60.0)
    )
    assert result.executed_ticks == 12
    assert observed_timeouts == [30.0, 2.0]
