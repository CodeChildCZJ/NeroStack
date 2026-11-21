"""D28: ControlLoop.latest_snapshot() — 控制环每拍快照的只读缓存 (RPent observe 用, 不另读硬件)。"""
from __future__ import annotations

import numpy as np
import pytest

from realstack.apps.run import assemble_loop
from realstack.config.loader import load_profile
from realstack.core.clock import FakeClock
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.policy.fake_client import FakePolicyClient
from realstack.tests.test_collect_app import _cams


def _loop():
    clock = FakeClock()
    prof = load_profile("b3_sync", ["control.backend=movej"])
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    chunk = np.zeros((prof.control.horizon, 8), np.float32)
    return assemble_loop(prof, arm=FakeArm(clock=clock), gripper=FakeGripper(width0=0.04, clock=clock), cameras=cams,
                         client=FakePolicyClient([chunk], clock=clock), clock=clock, probe=False,
                         stale_after_s=float("inf"))


def test_latest_snapshot_none_before_run_then_last_tick():
    loop = _loop()
    assert loop.latest_snapshot() is None
    loop.run(max_steps=5)
    snap = loop.latest_snapshot()
    assert snap is not None and snap.tick == 4
    assert {"high", "wrist"} <= set(snap.images)
    assert np.isfinite(snap.arm.value.gripper) and snap.arm.value.q.shape == (7,)


def test_latest_snapshot_is_immutable():
    loop = _loop()
    loop.run(max_steps=2)
    snap = loop.latest_snapshot()
    with pytest.raises(Exception):
        snap.tick = 99                                   # frozen dataclass
    with pytest.raises(ValueError):
        snap.images["high"].value.rgb[0, 0, 0] = 1        # 图像只读 (Image 构造时拷贝)
