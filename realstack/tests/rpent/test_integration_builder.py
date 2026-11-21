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
from realstack.rpent.integration import RPentCompositionCallbacks, build_nero_rpent
from realstack.rpent.state_builder import RuntimeView


class Provider:
    def capture_runtime_view(self):
        contracts = nero_capability_contracts()
        snapshot = CapabilityResolver(contracts).resolve(
            {
                item.capability_id: CapabilityStatus(
                    item.capability_id,
                    CapabilityState.AVAILABLE,
                    calibration=CalibrationState.VALID if item.required_calibrations else CalibrationState.NOT_REQUIRED,
                    health=HealthState.HEALTHY,
                )
                for item in contracts
            },
            revision=0,
            captured_at_monotonic_s=0.0,
        )
        observation = ObservationDescriptor(
            "joint", 0.0, 0.0, 0, 0.0, True, (8,), "float64", unit="mixed"
        )
        return RuntimeView(
            "env", "nero", 0, EnvLifecycle.CREATED, 0.0, (0.0,) * 7, None, 0.0,
            "HOLD", "HOLD", {"joint_state": observation}, snapshot,
        )


def test_builder_wires_complete_boundary_without_hardware_handles():
    provider = Provider()
    snapshot = provider.capture_runtime_view().capability_snapshot
    callbacks = RPentCompositionCallbacks(
        submit_chunk=lambda chunk, token: chunk,
        cancel_pending=lambda reason: None,
        request_hold=lambda reason: None,
        request_home=lambda: None,
        request_recover=lambda: None,
        get_capabilities=lambda: snapshot,
        snapshot_provider=provider,
        request_context=lambda: MutationContext("session", 1, "request", "key", 0, 10.0),
        task_language=lambda: "pick the blue block",
        camera_meta=lambda name: {"name": name},
        render_camera=lambda name, depth: None,
        observation_mapper=lambda state: (
            {"frames": {}, "state": {"joint_position": np.zeros(8)}, "views": {}, "snapshot_id": "env:0"},
            {"episode_status": {}, "robot_state": {}, "commanded_qpos": None},
        ),
        resolve_step_result=lambda result, all_frames: result,
    )
    limits = np.deg2rad(np.asarray([
        [-157.0, 157.0], [-100.5, 104.2], [-160.7, 160.0], [-60.0, 126.0],
        [-160.7, 160.0], [-43.5, 55.0], [-97.4, 98.1],
    ]))
    composition = build_nero_rpent(
        clock=FakeClock(), callbacks=callbacks, joint_limits_rad=limits,
        task_id="pick_blue", max_episode_steps=100,
    )
    assert composition.facade.get_action_spec()["qpos"]["low"][:7] == pytest.approx(limits[:, 0])
    assert composition.facade.get_env_meta()["execution"]["execution_horizon"] == 8
    assert composition.control_tick() is False


def test_builder_rejects_malformed_joint_limits_and_incomplete_snapshot_provider():
    with pytest.raises(TypeError, match="capture_runtime_view"):
        RPentCompositionCallbacks(
            *([lambda *args: None] * 6),
            snapshot_provider=object(),
            request_context=lambda: None,
            task_language=lambda: "",
            camera_meta=lambda name: {},
            render_camera=lambda name, depth: None,
            observation_mapper=lambda state: ({}, {}),
            resolve_step_result=lambda result, all_frames: result,
        )



def test_builder_configures_vla_with_the_composition_adapter():
    provider = Provider()
    snapshot = provider.capture_runtime_view().capability_snapshot
    callbacks = RPentCompositionCallbacks(
        submit_chunk=lambda chunk, token: chunk,
        cancel_pending=lambda reason: None,
        request_hold=lambda reason: None,
        request_home=lambda: None,
        request_recover=lambda: None,
        get_capabilities=lambda: snapshot,
        snapshot_provider=provider,
        request_context=lambda: MutationContext("session", 1, "request", "key", 0, 10.0),
        task_language=lambda: "pick",
        camera_meta=lambda name: {"name": name},
        render_camera=lambda name, depth: None,
        observation_mapper=lambda state: ({}, {}),
        resolve_step_result=lambda result, all_frames: result,
    )
    configured = []

    class Orchestrator:
        def __init__(self, adapter):
            self.adapter = adapter

    composition = build_nero_rpent(
        clock=FakeClock(),
        callbacks=callbacks,
        joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
        task_id="pick",
        max_episode_steps=8,
        configure_vla=lambda adapter: configured.append(adapter) or Orchestrator(adapter),
    )

    assert configured == [composition.adapter]
    assert composition.facade.vla_orchestrator.adapter is composition.adapter


def test_builder_rejects_a_vla_orchestrator_with_a_different_adapter():
    provider = Provider()
    snapshot = provider.capture_runtime_view().capability_snapshot
    callbacks = RPentCompositionCallbacks(
        submit_chunk=lambda chunk, token: chunk,
        cancel_pending=lambda reason: None,
        request_hold=lambda reason: None,
        request_home=lambda: None,
        request_recover=lambda: None,
        get_capabilities=lambda: snapshot,
        snapshot_provider=provider,
        request_context=lambda: MutationContext("session", 1, "request", "key", 0, 10.0),
        task_language=lambda: "pick",
        camera_meta=lambda name: {"name": name},
        render_camera=lambda name, depth: None,
        observation_mapper=lambda state: ({}, {}),
        resolve_step_result=lambda result, all_frames: result,
    )

    with pytest.raises(ValueError, match="share the RPent composition adapter"):
        build_nero_rpent(
            clock=FakeClock(),
            callbacks=callbacks,
            joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
            task_id="pick",
            max_episode_steps=8,
            vla_orchestrator=type("Orchestrator", (), {"adapter": object()})(),
        )
