import threading

from realstack.apps.rpent_intervention import RPentInterventionSource
from realstack.core.clock import FakeClock
from realstack.core.events import InterventionEvent, NullInterventionSource


def test_rpc_hold_is_delivered_once_and_coalesces_without_touching_loop():
    clock = FakeClock()
    source = RPentInterventionSource(NullInterventionSource(), clock)
    worker = threading.Thread(target=lambda: [source.request_hold("lease_expired") for _ in range(100)])
    worker.start()
    worker.join(timeout=1)
    assert not worker.is_alive()
    events = source.poll()
    assert len(events) == 1 and events[0].action == "hold" and events[0].key == "rpent"
    assert events[0].t == clock.now()
    assert events[0].data == {"reason": "lease_expired"}
    assert source.poll() == []


def test_request_arriving_during_poll_is_preserved_and_appended_after_resume():
    class Previous:
        def poll(self):
            source.request_hold("concurrent")
            return [InterventionEvent(0, "r", "resume")]

    source = RPentInterventionSource(Previous(), FakeClock())
    assert [e.action for e in source.poll()] == ["resume"]
    assert [e.action for e in source.poll()] == ["resume", "hold"]
