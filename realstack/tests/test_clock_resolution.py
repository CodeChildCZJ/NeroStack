"""MonotonicClock 必须是高分辨率时钟 (Windows time.monotonic 只有 15.6 ms 粒度)。"""
from realstack.core.clock import MonotonicClock


def test_monotonic_clock_sub_ms_resolution():
    c = MonotonicClock()
    t0 = c.now()
    deltas = set()
    for _ in range(2000):
        t1 = c.now()
        if t1 > t0:
            deltas.add(t1 - t0)
            t0 = t1
        if len(deltas) > 5:
            break
    assert deltas and min(deltas) < 1e-3, f"clock step too coarse: {min(deltas) if deltas else None}"


def test_monotonic_clock_never_goes_backwards():
    c = MonotonicClock()
    prev = c.now()
    for _ in range(10000):
        t = c.now()
        assert t >= prev
        prev = t
