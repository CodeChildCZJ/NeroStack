import pytest

from realstack.core.clock import FakeClock
from realstack.core.errors import SafetyFault
from realstack.core.events import ListSink
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyMode, SafetyState
from realstack.safety.watchdog import Watchdog


def _mk():
    sink = ListSink()
    return sink, SafetyState(sink, FakeClock())


def test_third_consecutive_fail_holds():
    sink, st = _mk()
    fc = FaultCounter("cam", 3, st)
    fc.fail("a"); fc.fail("b")
    assert st.mode is SafetyMode.RUNNING
    fc.fail("c")
    assert st.mode is SafetyMode.HOLD
    kinds = [e.kind for e in sink.events]
    assert kinds.count("fault") == 3
    ev = [e for e in sink.events if e.kind == "safety_mode"][0]
    assert ev.data == {"from": "RUNNING", "to": "HOLD", "reason": "cam x3"}


def test_ok_resets_count():
    _, st = _mk()
    fc = FaultCounter("cam", 3, st)
    fc.fail(); fc.fail(); fc.ok(); fc.fail(); fc.fail()
    assert st.mode is SafetyMode.RUNNING


def test_fault_cannot_resume_directly():
    sink, st = _mk()
    st.fault("boom")
    with pytest.raises(SafetyFault):
        st.resume()
    assert st.mode is SafetyMode.FAULT
    st.hold("x")  # 不降级
    assert st.mode is SafetyMode.FAULT
    st.clear()
    assert st.mode is SafetyMode.HOLD
    st.resume()
    assert st.mode is SafetyMode.RUNNING
    assert [e.data["to"] for e in sink.events] == ["FAULT", "HOLD", "RUNNING"]


def test_watchdog_timeout_holds():
    sink, st = _mk()
    clk = st.clock
    wd = Watchdog(1.0, clk, st)
    clk.advance(0.9)
    assert not wd.check()
    wd.feed()
    clk.advance(1.01)
    assert wd.check()
    assert st.mode is SafetyMode.HOLD
    assert sink.events[-1].data["reason"] == "watchdog"


def test_fault_counter_reset_clears_without_emit():
    sink, st = _mk()
    fc = FaultCounter("cam", 3, st)
    fc.fail(); fc.fail()
    n = len(sink.events)
    fc.reset()
    assert fc.count == 0 and len(sink.events) == n
    fc.fail()
    assert st.mode is SafetyMode.RUNNING


def test_watchdog_reset_is_feed():
    clk = FakeClock()
    st = SafetyState(ListSink(), clk)
    wd = Watchdog(1.0, clk, st)
    clk.advance(0.9)
    wd.reset()
    clk.advance(0.9)
    assert wd.check() is False and st.mode is SafetyMode.RUNNING
