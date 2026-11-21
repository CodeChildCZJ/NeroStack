import operator

import numpy as np

from realstack.core.clock import FakeClock
from realstack.core.events import ListSink
from realstack.core.units import RAD2DEG
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.perception.contracts.agilex_b8 import AgilexB8Contract
from realstack.perception.hub import SensorHub
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyState
from realstack.tests.legacy_ref.build_b_obs import build_b_obs_from

PROMPT = "pick the pink sponge and place it in the blue bucket"


def snapshot_from(q_rad, g_m, high_bgr, wrist_bgr):
    clock = FakeClock()
    st = SafetyState(ListSink(), clock)
    cams = {"high": FakeCamera(name="high", frames=[high_bgr], clock=clock),
            "wrist": FakeCamera(name="wrist", frames=[wrist_bgr], clock=clock)}
    for c in cams.values():
        c.open()
    hub = SensorHub(FakeArm(q0=q_rad, clock=clock), FakeGripper(width0=g_m, clock=clock), cams, clock,
                    FaultCounter("arm", 3, st), {n: FaultCounter(n, 3, st) for n in cams})
    return hub.snapshot(0)


def test_agilex_b8_matches_legacy_build_b_obs():
    rng = np.random.default_rng(0)
    for _ in range(5):
        q_rad = rng.uniform(-1, 1, 7)
        g_m = float(rng.uniform(0, 0.08))
        high_bgr = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        wrist_bgr = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        legacy_state8 = np.array([float(x) * RAD2DEG for x in q_rad] + [g_m * 1000.0], dtype=np.float32)
        want = build_b_obs_from(legacy_state8, high_bgr, wrist_bgr, PROMPT)
        got = AgilexB8Contract().encode(snapshot_from(q_rad, g_m, high_bgr, wrist_bgr), PROMPT, {})
        assert want.keys() == got.keys()
        for k in want:
            (np.testing.assert_array_equal if k != "prompt" else operator.eq)(got[k], want[k])
        assert got["observation/state"].dtype == np.float32
