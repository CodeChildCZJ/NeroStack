from types import SimpleNamespace

import numpy as np
import pytest

from realstack.core.types import Source
from realstack.rpent.defaults import conservative_nero_capabilities
from realstack.rpent.contracts import EnvLifecycle, MutationContext, ObservationDescriptor
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.integration import RPentCompositionCallbacks
from realstack.rpent.policy_adapter import IntentToken
from realstack.rpent.state_builder import RuntimeView
from realstack.apps.rpent_binding import build_nero_rpent_binding
from realstack.apps.rpent_intent_source import RPentIntentSource

from .test_intent_source import _chunk, _loop as _running_loop


def _loop():
    loop, motion, source = _running_loop()
    loop.parts.safety_state.hold("binding_setup")
    return loop, motion, source


class Provider:
    def __init__(self, clock):
        self.clock = clock

    def capture_runtime_view(self):
        captured = self.clock.now()
        descriptor = ObservationDescriptor(
            "joint", captured, captured, 0, 0.0, True, (8,), "float64", unit="mixed"
        )
        return RuntimeView(
            "env",
            "nero",
            0,
            EnvLifecycle.CREATED,
            captured,
            (0.0,) * 7,
            None,
            0.0,
            "HOLD",
            "POLICY",
            {"joint_state": descriptor},
            conservative_nero_capabilities(revision=0, captured_at_monotonic_s=captured),
        )


def callbacks_for(source, clock):
    provider = Provider(clock)
    return RPentCompositionCallbacks(
        submit_chunk=source.submit,
        cancel_pending=source.cancel_pending,
        request_hold=lambda reason: None,
        request_home=lambda: None,
        request_recover=lambda: None,
        get_capabilities=lambda: provider.capture_runtime_view().capability_snapshot,
        snapshot_provider=provider,
        request_context=lambda: MutationContext("session", 1, "request", "key", 0, 10.0),
        task_language=lambda: "pick",
        camera_meta=lambda name: {"name": name},
        render_camera=lambda name, depth: None,
        observation_mapper=lambda state: (
            {
                "frames": {},
                "state": {"joint_position": np.zeros(8)},
                "views": {},
                "snapshot_id": "env:0",
            },
            {},
        ),
        resolve_step_result=lambda result, all_frames: result,
    )


@pytest.mark.parametrize("with_loom", [False, True])
def test_binding_installs_isolated_source_and_worker_lease_check_without_starting_server(with_loom):
    loop, _, previous_source = _loop()
    clock = loop.clock
    stops = []
    backend = SimpleNamespace(clock=clock, request_stop=stops.append) if with_loom else None
    binding = build_nero_rpent_binding(
        loop=loop,
        clock=clock,
        configure_callbacks=lambda source: callbacks_for(source, clock),
        joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
        task_id="pick",
        max_episode_steps=8,
        capture_observation=lambda: {},
        submit_wire_inference=lambda payload: None,
        check_start_precondition=lambda value: True,
        server_metadata={"wire_units": "deg_mm", "model_horizon": 10},
        loom_backend=backend,
    )

    assert isinstance(binding.source, RPentIntentSource)
    assert loop.parts.arbiter.sources[Source.POLICY]._inner is binding.source
    assert binding.composition.facade.vla_orchestrator.adapter is binding.composition.adapter
    assert loop.parts.arbiter.active is Source.POLICY
    assert not hasattr(loop.parts, "tick_hooks")
    assert binding.server is None
    assert ("env.get_robot_state" in binding.composition.facade.method_table()) is with_loom

    if with_loom:
        from realstack.tests.test_nero_loom_geometry import views_for

        views = views_for()
        binding.composition.facade.observation_mapper = lambda state: (
            {"frames": {name: view["rgb"] for name, view in views.items()},
             "state": {"joint_position": np.zeros(8)}, "views": views, "snapshot_id": "binding:0"},
            {},
        )
        observation, info = binding.composition.facade.observe()
        assert info["loom_artifacts_state"]["state"] == "OK"
        assert np.array_equal(observation["loom_artifacts"]["cam_high.png"], views["cam_high"]["rgb"])

    lease = binding.composition.runtime.acquire("owner", "session", ttl_s=0.01)
    assert lease.session_id == "session"
    clock.advance(0.02)
    binding.poll_once()
    loop.run(max_steps=1)
    assert binding.composition.runtime.leases.active is None
    assert bool(stops) is with_loom

    binding.close()
    assert loop.parts.arbiter.sources[Source.POLICY]._inner is binding.source
    binding.detach()
    assert loop.parts.arbiter.sources[Source.POLICY] is previous_source


def test_binding_rejects_callbacks_that_bypass_its_intent_source():
    loop, _, _ = _loop()
    clock = loop.clock

    def wrong_callbacks(source):
        callbacks = callbacks_for(source, clock)
        return RPentCompositionCallbacks(
            submit_chunk=lambda chunk, token: chunk,
            cancel_pending=callbacks.cancel_pending,
            request_hold=callbacks.request_hold,
            request_home=callbacks.request_home,
            request_recover=callbacks.request_recover,
            get_capabilities=callbacks.get_capabilities,
            snapshot_provider=callbacks.snapshot_provider,
            request_context=callbacks.request_context,
            task_language=callbacks.task_language,
            camera_meta=callbacks.camera_meta,
            render_camera=callbacks.render_camera,
            observation_mapper=callbacks.observation_mapper,
            resolve_step_result=callbacks.resolve_step_result,
        )

    with pytest.raises(ValueError, match="binding intent source"):
        build_nero_rpent_binding(
            loop=loop,
            clock=clock,
            configure_callbacks=wrong_callbacks,
            joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
            task_id="pick",
            max_episode_steps=8,
            capture_observation=lambda: {},
            submit_wire_inference=lambda payload: None,
            check_start_precondition=lambda value: True,
        )



def test_binding_server_start_requires_main_thread():
    loop, _, _ = _loop()
    clock = loop.clock
    binding = build_nero_rpent_binding(
        loop=loop,
        clock=clock,
        configure_callbacks=lambda source: callbacks_for(source, clock),
        joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
        task_id="pick",
        max_episode_steps=8,
        capture_observation=lambda: {},
        submit_wire_inference=lambda payload: None,
        check_start_precondition=lambda value: True,
        server_metadata={"wire_units": "deg_mm", "model_horizon": 10},
    )
    errors = []

    import threading

    worker = threading.Thread(target=lambda: _capture_start_error(binding, errors))
    worker.start()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert len(errors) == 1
    assert "main thread" in str(errors[0])
    assert binding.server is None
    binding.close()


def _capture_start_error(binding, errors):
    try:
        binding.start_server()
    except BaseException as error:
        errors.append(error)



def test_binding_rejects_wrong_control_rate_and_clock():
    loop, _, _ = _loop()
    clock = loop.clock
    loop.profile.control.hz = 100.0

    with pytest.raises(ValueError, match="30 Hz"):
        build_nero_rpent_binding(
            loop=loop,
            clock=clock,
            configure_callbacks=lambda source: callbacks_for(source, clock),
            joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
            task_id="pick",
            max_episode_steps=8,
            capture_observation=lambda: {},
            submit_wire_inference=lambda payload: None,
            check_start_precondition=lambda value: True,
        )


    loop.profile.control.hz = 30.0
    bind_receipts = loop.parts.motion.bind_receipts
    loop.parts.motion.bind_receipts = None
    with pytest.raises(ValueError, match="execution receipts"):
        build_nero_rpent_binding(
            loop=loop,
            clock=clock,
            configure_callbacks=lambda source: callbacks_for(source, clock),
            joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
            task_id="pick",
            max_episode_steps=8,
            capture_observation=lambda: {},
            submit_wire_inference=lambda payload: None,
            check_start_precondition=lambda value: True,
        )
    loop.parts.motion.bind_receipts = bind_receipts
    from realstack.core.clock import FakeClock

    with pytest.raises(ValueError, match="control-loop clock"):
        build_nero_rpent_binding(
            loop=loop,
            clock=FakeClock(),
            configure_callbacks=lambda source: callbacks_for(source, clock),
            joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
            task_id="pick",
            max_episode_steps=8,
            capture_observation=lambda: {},
            submit_wire_inference=lambda payload: None,
            check_start_precondition=lambda value: True,
        )


def test_binding_rejects_wrong_metadata_and_restores_previous_source():
    loop, _, previous_source = _loop()
    sources = []

    def configure(source):
        sources.append(source)
        return callbacks_for(source, loop.clock)

    with pytest.raises(RPentError, match="wire_units") as raised:
        build_nero_rpent_binding(
            loop=loop,
            clock=loop.clock,
            configure_callbacks=configure,
            joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
            task_id="pick",
            max_episode_steps=8,
            capture_observation=lambda: {},
            submit_wire_inference=lambda payload: None,
            check_start_precondition=lambda value: True,
            server_metadata={"wire_units": "rad_grip01", "model_horizon": 10},
        )

    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH
    assert loop.parts.arbiter.sources[Source.POLICY] is previous_source
    assert not hasattr(loop.parts, "tick_hooks")
    assert len(sources) == 1
    chunk = _chunk()
    with pytest.raises(RPentError) as closed:
        sources[0].submit(chunk, IntentToken(0, chunk.action_id))
    assert closed.value.code is ErrorCode.INVALID_STATE


def _binding_for(loop):
    return build_nero_rpent_binding(
        loop=loop, clock=loop.clock,
        configure_callbacks=lambda source: callbacks_for(source, loop.clock),
        joint_limits_rad=np.c_[np.full(7, -1.0), np.full(7, 1.0)],
        task_id="pick", max_episode_steps=8,
        capture_observation=lambda: {}, submit_wire_inference=lambda payload: None,
        check_start_precondition=lambda value: True,
        server_metadata={"wire_units": "deg_mm", "model_horizon": 10},
    )


def test_close_does_not_revive_previous_policy_and_detach_requires_safe_state():
    loop, _, previous = _loop()
    previous_intervention = loop.parts.intervention
    binding = _binding_for(loop)
    binding.start_background()
    loop.parts.safety_state.resume()
    binding.close()
    assert binding.worker_error is None
    assert loop.parts.arbiter.sources[Source.POLICY]._inner is binding.source
    with pytest.raises(RuntimeError, match="HOLD or FAULT"):
        binding.detach()
    loop._tick(0, loop.dt, loop.clock.now())
    assert loop.parts.safety_state.mode.value == "HOLD"
    binding.detach()
    assert loop.parts.arbiter.sources[Source.POLICY] is previous
    assert loop.parts.intervention is previous_intervention


def test_attach_requires_hold_and_detach_invalidates_the_old_pending_chunk():
    loop, _, previous = _loop()
    loop.parts.safety_state.resume()
    with pytest.raises(ValueError, match="attach requires HOLD or FAULT"):
        _binding_for(loop)
    assert loop.parts.arbiter.sources[Source.POLICY] is previous
    loop.parts.safety_state.hold("attach")
    previous.submit(_chunk(), IntentToken(0, "action"))
    binding = _binding_for(loop)
    binding.close()
    binding.detach()
    from realstack.policy.sources import STARVED

    assert previous.next_target(0, None) is STARVED
    previous.drain_reset()
    assert previous.pending() is None


def test_receipt_worker_exception_requests_hold_without_ending_control_loop(monkeypatch):
    import threading

    loop, _, _ = _loop()
    binding = _binding_for(loop)
    called = threading.Event()

    def broken():
        called.set()
        raise RuntimeError("injected receipt error")

    monkeypatch.setattr(binding.monitor, "poll", broken)
    binding.start_background()
    assert called.wait(timeout=1)
    binding._worker.join(timeout=1)
    assert not binding._worker.is_alive()
    assert "injected receipt error" in binding.worker_error
    loop._tick(0, loop.dt, loop.clock.now())
    assert loop.parts.safety_state.mode.value == "HOLD"
    with pytest.raises(RuntimeError, match="cannot start"):
        binding.start_background()
    binding.close()
