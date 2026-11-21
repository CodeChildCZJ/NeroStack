"""Exercise receipts and the online tracker together after branch integration."""

from types import SimpleNamespace

import numpy as np
import pytest

from realstack.control.receipts import ReceiptLog
from realstack.core.clock import FakeClock
from realstack.core.types import JointTarget


def test_replacing_a_smoothed_target_never_marks_it_written():
    pytest.importorskip("ruckig")
    from realstack.tests.test_online_ruckig import _prepare, _smooth

    clock = FakeClock()
    backend, arm, faults = _smooth(clock)
    _prepare(backend)
    log = ReceiptLog(clock)
    backend.bind_receipts(log)

    def submit(value, index):
        target = JointTarget(q=np.full(7, value), gripper=None)
        ref = log.submit(
            tick=index, source="policy", chunk_id=1, chunk_index=index,
            mode="RUNNING", target=target, safety_changes=[],
            measured=SimpleNamespace(q=np.zeros(7), gripper=None),
        )
        assert backend.set_target(target, ref=ref)
        log.ack(ref, True)
        return ref

    old = submit(0.08, 0)
    backend.step(0.0)
    clock.advance(0.01)
    current = submit(0.02, 1)
    for _ in range(100):
        backend.step(clock.now())
        clock.advance(0.01)

    events = log.since(0).events
    assert any(e.kind == "superseded" and e.ref_seq == old for e in events)
    assert not any(e.kind == "written" and e.ref_seq == old for e in events)
    written = [e for e in events if e.kind == "written" and e.ref_seq == current]
    assert len(written) == 1 and written[0].part == "arm"
    assert np.allclose(arm.read().q, 0.02)
    assert not faults.fails
