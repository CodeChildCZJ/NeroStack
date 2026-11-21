import dataclasses

import numpy as np
import pytest

from realstack.core.clock import FakeClock
from realstack.rpent.capabilities import (
    CalibrationState,
    CapabilityResolver,
    CapabilityState,
    CapabilityStatus,
    HealthState,
    nero_capability_contracts,
)
from realstack.rpent.contracts import EnvLifecycle, MutationContext, ObservationDescriptor
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.integration import RPentCompositionCallbacks, build_nero_rpent
from realstack.rpent.rpc import RPCDispatcher, RPCRequest
from realstack.rpent.state_builder import RuntimeView
from realstack.rpent.upstream import UpstreamMethodMap
from realstack.rpent.vla import VLAOrchestrator


JOINT_LIMITS_RAD = np.deg2rad(
    np.asarray(
        [
            [-157.0, 157.0],
            [-100.5, 104.2],
            [-160.7, 160.0],
            [-60.0, 126.0],
            [-160.7, 160.0],
            [-43.5, 55.0],
            [-97.4, 98.1],
        ]
    )
)


class Immediate:
    def __init__(self, value):
        self.value = value
        self.cancelled = False

    def result(self, timeout_s):
        del timeout_s
        return self.value

    def cancel(self):
        self.cancelled = True


def _snapshot(revision=0):
    contracts = nero_capability_contracts()
    return CapabilityResolver(contracts).resolve(
        {
            item.capability_id: CapabilityStatus(
                item.capability_id,
                CapabilityState.AVAILABLE,
                calibration=(
                    CalibrationState.VALID
                    if item.required_calibrations
                    else CalibrationState.NOT_REQUIRED
                ),
                health=HealthState.HEALTHY,
            )
            for item in contracts
        },
        revision=revision,
        captured_at_monotonic_s=0.0,
    )


class Provider:
    def capture_runtime_view(self):
        observation = ObservationDescriptor(
            "joint", 0.0, 0.0, 0, 0.0, True, (8,), "float64", unit="mixed"
        )
        return RuntimeView(
            "env",
            "nero",
            0,
            EnvLifecycle.CREATED,
            0.0,
            (0.0,) * 7,
            None,
            0.0,
            "HOLD",
            "HOLD",
            {"joint_state": observation},
            _snapshot(),
        )


def _composition(*, clock=None, holds=None, vla_orchestrator=None):
    clock = clock or FakeClock()
    holds = holds if holds is not None else []
    snapshot = _snapshot()
    callbacks = RPentCompositionCallbacks(
        submit_chunk=lambda chunk, token: chunk,
        cancel_pending=lambda reason: None,
        request_hold=holds.append,
        request_home=lambda: None,
        request_recover=lambda: None,
        get_capabilities=lambda: snapshot,
        snapshot_provider=Provider(),
        request_context=lambda: MutationContext(
            "fallback", 1, "fallback", "fallback", 0, 100.0
        ),
        task_language=lambda: "pick the blue block",
        camera_meta=lambda name: {"name": name},
        render_camera=lambda name, depth: None,
        observation_mapper=lambda state: (
            {
                "frames": {},
                "state": {"joint_position": np.zeros(8)},
                "views": {},
                "snapshot_id": "env:0",
            },
            {"episode_status": {}, "robot_state": {}, "commanded_qpos": None},
        ),
        resolve_step_result=lambda result, all_frames: result,
    )
    return build_nero_rpent(
        clock=clock,
        callbacks=callbacks,
        joint_limits_rad=JOINT_LIMITS_RAD,
        task_id="pick_blue",
        max_episode_steps=100,
        vla_orchestrator=vla_orchestrator,
    )


def _mutation(lease, *, key, revision=None, fencing_token=None):
    return {
        "session_id": lease["session_id"],
        "fencing_token": (
            lease["fencing_token"] if fencing_token is None else fencing_token
        ),
        "request_id": f"request-{key}",
        "idempotency_key": key,
        "expected_env_revision": (
            lease["env_revision"] if revision is None else revision
        ),
        "deadline_monotonic_s": 100.0,
    }


def test_method_table_registers_every_stable_wire_name_and_dispatches_leases():
    composition = _composition()
    facade = composition.facade
    table = facade.method_table()
    expected = {getattr(facade.methods, item.name) for item in dataclasses.fields(UpstreamMethodMap)}
    assert set(table) == expected
    assert len(table) == len(dataclasses.fields(UpstreamMethodMap))
    assert all(callable(handler) for handler in table.values())

    dispatcher = RPCDispatcher(table)
    acquired = dispatcher.dispatch(
        RPCRequest(
            "env.acquire",
            "rpc-acquire",
            {"owner_id": "owner", "session_id": "session", "ttl_s": 4.0},
        )
    )
    assert acquired.ok is True
    assert acquired.result["fencing_token"] == 1
    assert acquired.result["env_revision"] == 1

    heartbeat = dispatcher.dispatch(
        RPCRequest(
            "env.heartbeat",
            "rpc-heartbeat",
            {
                "session_id": "session",
                "fencing_token": 1,
                "ttl_s": 4.0,
            },
        )
    )
    assert heartbeat.ok is True
    assert heartbeat.result["env_revision"] == 1

    released = dispatcher.dispatch(
        RPCRequest(
            "env.release",
            "rpc-release",
            {"session_id": "session", "fencing_token": 1},
        )
    )
    assert released.ok is True
    assert released.result == {"released": True, "env_revision": 2}


def test_wire_mutation_enforces_fencing_revision_and_request_stop_idempotency():
    holds = []
    composition = _composition(holds=holds)
    facade = composition.facade
    lease = facade.acquire("owner", "session")
    mutation = _mutation(lease, key="stop")

    assert facade.request_stop(mutation=mutation) == {
        "stop_requested": True,
        "hold_confirmed": False,
    }
    assert facade.request_stop(mutation=mutation) == {
        "stop_requested": True,
        "hold_confirmed": False,
    }
    assert holds.count("upstream_request_stop") == 1

    with pytest.raises(RPentError) as stale_revision:
        facade.request_stop(
            mutation=_mutation(lease, key="stale-revision", revision=lease["env_revision"])
        )
    assert stale_revision.value.code is ErrorCode.STALE_REVISION

    with pytest.raises(RPentError) as stale_fencing:
        facade.request_stop(
            mutation=_mutation(
                lease,
                key="stale-fencing",
                revision=composition.runtime.state.revision,
                fencing_token=lease["fencing_token"] + 1,
            )
        )
    assert stale_fencing.value.code is ErrorCode.STALE_FENCING_TOKEN


def test_keyword_vla_act_builds_request_from_wire_payload():
    clock = FakeClock()
    inferences = []
    executions = []
    holder = {}

    def infer(observation, prompt):
        inferences.append((observation, prompt))
        return Immediate(np.zeros((10, 8)))

    def execute(submission, remaining, deadline):
        executions.append((submission, remaining, deadline))
        return Immediate({"status": "COMPLETED", "executed_ticks": remaining})

    orchestrator = VLAOrchestrator(
        clock,
        # The composition and orchestrator must share the same authority adapter.
        # Rebound after composition construction below.
        None,
        lambda: {"fresh": True, "observation_ref": "obs", "sequence": 1},
        infer,
        execute,
        lambda precondition: precondition == "HOME_START_REQUIRED",
    )
    composition = _composition(clock=clock)
    orchestrator.adapter = composition.adapter
    composition.facade.vla_orchestrator = orchestrator
    holder["composition"] = composition

    lease = composition.facade.acquire("owner", "session")
    result = composition.facade.method_table()["env.vla_act"](
        mutation=_mutation(lease, key="vla"),
        task_text="pick the blue block",
        policy_ref="pi05_nero_joint",
        step_budget=8,
        episode_budget_limit=100,
        inference_timeout_s=2.0,
        first_inference_timeout_s=30.0,
        execution_deadline_s=60.0,
        start_precondition="HOME_START_REQUIRED",
        executor_profile="realstack",
    )

    assert result.executed_ticks == 8
    assert result.status.value == "COMPLETED"
    assert inferences[0][1] == "pick the blue block"
    assert executions[0][1] == 8



def test_chunk_step_counts_partial_execution_once_across_idempotent_retry():
    clock = FakeClock()
    holds = []
    snapshot = _snapshot()
    composition = None

    def resolve(submission, all_frames):
        del submission, all_frames
        observation = {
            "frames": {},
            "state": {"joint_position": np.zeros(8)},
            "views": {},
            "snapshot_id": "env:partial",
        }
        return observation, 0.0, False, False, {
            "requested_actions": 3,
            "executed_actions": 2,
        }

    callbacks = RPentCompositionCallbacks(
        submit_chunk=lambda chunk, token: chunk,
        cancel_pending=lambda reason: None,
        request_hold=holds.append,
        request_home=lambda: None,
        request_recover=lambda: None,
        get_capabilities=lambda: snapshot,
        snapshot_provider=Provider(),
        request_context=lambda: None,
        task_language=lambda: "pick",
        camera_meta=lambda name: {"name": name},
        render_camera=lambda name, depth: None,
        observation_mapper=lambda state: ({}, {}),
        resolve_step_result=resolve,
    )
    composition = build_nero_rpent(
        clock=clock,
        callbacks=callbacks,
        joint_limits_rad=JOINT_LIMITS_RAD,
        task_id="pick",
        max_episode_steps=100,
    )
    facade = composition.facade
    lease = facade.acquire("owner", "session")
    mutation = _mutation(lease, key="partial")
    actions = np.zeros((3, 8))

    first = facade.chunk_step(actions, mutation=mutation)
    second = facade.chunk_step(actions, mutation=mutation)

    assert first[4]["executed_actions"] == second[4]["executed_actions"] == 2
    assert composition.runtime.state.episode_step == 2
