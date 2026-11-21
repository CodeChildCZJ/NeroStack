import numpy as np
import pytest

from realstack.config.loader import load_profile
from realstack.core.errors import SafetyFault
from realstack.core.types import ArmState, JointTarget
from realstack.core.units import DEG2RAD
from realstack.safety.chain import SafetyChain
from realstack.safety.filters import (GripperClip, JointLimitClip, NonFiniteHold, RateLimit,
                                      SafetyContext)

DT = 1 / 30
MAXV = 8 * DEG2RAD * 30  # 8 deg/帧 @30Hz


def ctx(prev=None, measured=None):
    return SafetyContext(prev=prev, measured=measured, dt_nominal=DT, dt_measured=DT)


def T(q=None, g=0.05):
    return JointTarget(q=np.zeros(7) if q is None else q, gripper=g)


def bad(q=None, g=0.05):
    """绕过 JointTarget 校验造非有限目标 (校验只拦构造期)。"""
    t = object.__new__(JointTarget)
    object.__setattr__(t, "q", np.array(np.zeros(7) if q is None else q, dtype=float))
    object.__setattr__(t, "gripper", g)
    return t


def test_nonfinite_uses_prev():
    prev = T(np.full(7, 0.1))
    q = np.zeros(7); q[2] = np.nan
    out, ch = NonFiniteHold().apply(bad(q), ctx(prev))
    assert out is prev and ch == ["nonfinite_hold:prev"]


def test_nonfinite_gripper_uses_prev():
    prev = T(g=0.03)
    out, ch = NonFiniteHold().apply(bad(g=float("inf")), ctx(prev))
    assert out is prev and ch


def test_nonfinite_no_prev_uses_measured():
    m = ArmState(q=np.full(7, 0.2), gripper=0.04, status={})
    q = np.zeros(7); q[0] = np.inf
    out, ch = NonFiniteHold().apply(bad(q), ctx(None, m))
    np.testing.assert_array_equal(out.q, m.q)
    assert out.gripper == 0.04 and ch


def test_nonfinite_nothing_raises():
    with pytest.raises(SafetyFault):
        NonFiniteHold().apply(bad(np.full(7, np.nan)), ctx())


def test_finite_passthrough():
    t = T()
    out, ch = NonFiniteHold().apply(t, ctx())
    assert out is t and ch == []


def test_joint_limit_clip():
    lim = np.tile([-1.0, 1.0], (7, 1))
    q = np.zeros(7); q[1] = 2.0; q[4] = -3.0
    out, ch = JointLimitClip(lim).apply(T(q), ctx())
    assert out.q[1] == 1.0 and out.q[4] == -1.0
    assert ch == ["joint_limit:j2", "joint_limit:j5"]
    out, ch = JointLimitClip(lim).apply(T(np.full(7, 1.0)), ctx())
    assert ch == []  # 恰在上限不算改动


def test_gripper_clip():
    g = GripperClip()
    assert g.apply(T(g=0.2), ctx())[0].gripper == 0.1
    assert g.apply(T(g=-0.01), ctx())[0].gripper == 0.0
    assert g.apply(T(g=0.1), ctx())[1] == []


def test_rate_limit_boundaries():
    f = RateLimit(MAXV, "nominal")
    prev = T()
    q = np.zeros(7); q[0] = 8 * DEG2RAD
    assert f.apply(T(q), ctx(prev))[1] == []  # 8 deg 刚好不截
    q[0] = 8.0001 * DEG2RAD
    out, ch = f.apply(T(q), ctx(prev))
    assert ch == ["rate_limit:j1"]
    assert out.q[0] == pytest.approx(8 * DEG2RAD, abs=1e-12)
    q[0] = -20 * DEG2RAD
    assert f.apply(T(q), ctx(prev))[0].q[0] == pytest.approx(-8 * DEG2RAD, abs=1e-12)


def test_rate_limit_no_prev_unlimited():
    q = np.zeros(7); q[0] = 1.5
    out, ch = RateLimit(MAXV).apply(T(q), ctx(None))
    assert out.q[0] == 1.5 and ch == []


def test_rate_limit_gripper_passthrough():
    out, ch = RateLimit(MAXV).apply(T(g=0.1), ctx(T(g=0.0)))
    assert out.gripper == 0.1 and ch == []


def test_rate_limit_dt_mode():
    prev = T(); q = np.zeros(7); q[0] = 0.5
    c = SafetyContext(prev=prev, measured=None, dt_nominal=DT, dt_measured=0.1)
    nom = RateLimit(MAXV, "nominal").apply(T(q), c)[0].q[0]
    mea = RateLimit(MAXV, "measured").apply(T(q), c)[0].q[0]
    assert nom == pytest.approx(MAXV * DT) and mea == pytest.approx(MAXV * 0.1)


def test_chain_default_order_and_prev_update():
    ch = SafetyChain.default(load_profile("ref"))
    assert [type(f) for f in ch.filters] == [NonFiniteHold, JointLimitClip, GripperClip, RateLimit]
    ch.reset(T())
    q = np.zeros(7); q[1] = 5.0  # 超 j2 限位(100deg) 且超速
    r = ch.apply(T(q, g=0.5), measured=None, dt_measured=DT)
    assert r.target.gripper == 0.1
    assert r.target.q[1] == pytest.approx(8 * DEG2RAD)
    assert "joint_limit:j2" in r.changes and "rate_limit:j2" in r.changes
    assert ch.prev is r.target


def test_chain_nonfinite_holds_and_keeps_prev():
    ch = SafetyChain.default(load_profile("ref"))
    base = T(np.full(7, 0.1)); ch.reset(base)
    r = ch.apply(bad(np.full(7, np.nan)), None, DT)
    np.testing.assert_array_equal(r.target.q, base.q)
    assert ch.prev is base


def test_chain_measured_fallback_still_clipped():
    ch = SafetyChain.default(load_profile("ref"))  # 无 prev
    mq = np.zeros(7); mq[1] = 5.0  # 测量值超 j2 限位
    meas = ArmState(q=mq, gripper=0.5, status={})
    r = ch.apply(bad(np.full(7, np.nan)), measured=meas, dt_measured=DT)
    assert "nonfinite_hold:measured" in r.changes and "joint_limit:j2" in r.changes
    assert r.target.q[1] < 5.0 and r.target.gripper == 0.1
