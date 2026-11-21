"""Plan 2a 新 profile + SDK 关节限位透传测试。

对标: LeRobot / Hydra 的 "配置即实验" 回归 (每个实验配置能加载, 旧配置快照不漂)。
差异: 旧 profile 快照对照的是 Plan 1 合入 (3f3693e) 时冻结的 JSON (tests/legacy_ref/plan1_profile_snapshots.json),
     新增字段只允许取 schema 默认值; 限位透传用假 SDK 工厂截获 create 参数, 不需要真机。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from pydantic import BaseModel

from realstack.apps.replay import build_replay_loop
from realstack.config.calib import load_joint_limits, load_safe_home
from realstack.config.loader import PKG, PROFILE_DIR, load_profile, profile_snapshot
from realstack.config.schema import Profile
from realstack.core.clock import FakeClock
from realstack.core.errors import ConfigError
from realstack.core.types import Source
from realstack.hw.nero.sdk_arm import NeroSdkArm, sdk_joint_limits_dict
from realstack.hw.replay.legacy_npz import load_legacy_traj
from realstack.hw.session import arm_extra_kwargs
from realstack.policy.dispatch import SyncDispatcher
from realstack.policy.fake_client import FakePolicyClient
from realstack.tests.test_hw_nero import CFG, FakeSdk
from realstack.tests.test_parity_e2e import REF_TRAJS_PASSING_LEGACY, legacy_expected

OLD = ["bench_act", "bench_n15", "bench_n17", "bench_oft", "bench_pi0", "bench_pi05", "bench_ref",
       "bench_smolvla", "ref"]
NEW_ONE_CHANGE = {  # profile -> (点路径, 期望值); 其余一切 = bench_ref
    "bench_ref_prefetch": (("policy", "executor"), "prefetch"),
    "bench_ref_blend": (("policy", "executor"), "blend"),
    "bench_ref_latch": (("policy", "shapers"), ["gripper_latch"]),
}
SNAP = Path(__file__).parent / "legacy_ref" / "plan1_profile_snapshots.json"


def _norm(o):
    pkg = str(PKG.resolve()).replace("\\", "/")
    root = str(PKG.resolve().parent).replace("\\", "/")
    if isinstance(o, dict):
        return {k: _norm(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_norm(v) for v in o]
    if isinstance(o, str):
        s = o.replace("\\", "/")
        if s.startswith(pkg):
            return "<PKG>" + s[len(pkg):]
        if s.startswith(root):
            return "<ROOT>" + s[len(root):]
    return o


def _snap(name, overrides=()):
    return _norm(json.loads(json.dumps(profile_snapshot(load_profile(name, overrides)))))


def _field_default_json(model: type[BaseModel], path: tuple[str, ...]):
    """沿 pydantic 模型取 path 末端字段的默认值 (json 形态)。"""
    cls = model
    for k in path[:-1]:
        ann = cls.model_fields[k].annotation
        cls = ann
    f = cls.model_fields[path[-1]]
    v = f.get_default(call_default_factory=True)
    return json.loads(json.dumps(v.model_dump(mode="json") if isinstance(v, BaseModel) else v, default=str))


# ---------------------------------------------------------------- 旧 profile 快照不漂
# 有意偏离 Plan 1 快照的字段 (每条须有 czj 的决定): 2026-11-10 关节限位改用厂家规格 (旧表只留给旧版回放 parity)
INTENDED_CHANGES = {("safety", "joint_limits_file"): "<PKG>/calib/joint_limits_spec.yaml"}
@pytest.mark.parametrize("name", OLD)
def test_old_profile_snapshot_equals_plan1_new_fields_only_defaults(name):
    want = json.loads(SNAP.read_text(encoding="utf-8"))["profiles"][name]
    got = _snap(name)

    def walk(w, g, path):
        assert isinstance(g, dict), path
        for k, wv in w.items():
            assert k in g, f"Plan 1 字段被删: {path + (k,)}"
            if isinstance(wv, dict):
                walk(wv, g[k], path + (k,))
            elif path + (k,) in INTENDED_CHANGES:  # 有意的行为变更 (czj 定), 显式列出
                assert g[k] == INTENDED_CHANGES[path + (k,)], f"{name}: {'.'.join(path + (k,))} {g[k]!r}"
            else:
                assert g[k] == wv, f"{name}: {'.'.join(path + (k,))} {g[k]!r} != Plan1 {wv!r}"
        for k in set(g) - set(w):  # 新增字段: 只能是 schema 默认值
            assert g[k] == _field_default_json(Profile, path + (k,)), f"{name}: 新字段 {path + (k,)} 不是默认值"

    walk(want, got, ())


def test_plan1_snapshot_covers_all_nine_old_profiles():
    assert sorted(json.loads(SNAP.read_text(encoding="utf-8"))["profiles"]) == sorted(OLD)


# ---------------------------------------------------------------- 新 profile: 各只改一项
def _diff(a, b, path=()):
    out = []
    for k in set(a) | set(b):
        if isinstance(a.get(k), dict) and isinstance(b.get(k), dict):
            out += _diff(a[k], b[k], path + (k,))
        elif a.get(k) != b.get(k):
            out.append(path + (k,))
    return out


@pytest.mark.parametrize("name", sorted(NEW_ONE_CHANGE))
def test_new_profile_changes_exactly_one_item_from_bench_ref(name):
    path, val = NEW_ONE_CHANGE[name]
    got, base = _snap(name), _snap("bench_ref")
    assert sorted(_diff(got, base)) == sorted([("name",), path])
    assert got["name"] == name
    node = got
    for k in path:
        node = node[k]
    assert node == val


@pytest.mark.parametrize("name,backend", [("bench_ref_streaming", "streaming_js"), ("bench_ref_mit", "mit")])
def test_streaming_and_mit_profiles_refuse_to_load_until_tuned(name, backend):
    with pytest.raises(ConfigError) as ei:
        load_profile(name)
    assert "TUNING_ON_ROBOT.md" in str(ei.value)
    text = (PROFILE_DIR / f"{name}.yaml").read_text(encoding="utf-8")
    assert f"backend: {backend}" in text
    assert "上机标定后填写" in text


def test_streaming_profile_loads_once_rate_filled_and_differs_only_in_control():
    got = _snap("bench_ref_streaming", ["control.streaming.rate_hz=100"])
    base = _snap("bench_ref")
    d = sorted(_diff(got, base))
    assert d == sorted([("name",), ("control", "backend"), ("control", "streaming", "rate_hz"),
                        ("control", "streaming", "smoothing", "enabled")])  # 11-14 D43: VLA streaming 开 Ruckig 平滑


def test_mit_profile_loads_once_gains_filled_and_differs_only_in_control():
    got = _snap("bench_ref_mit", ["control.mit.rate_hz=100", "control.mit.kp=[5,5,5,5,5,5,5]",
                                  "control.mit.kd=[0.5,0.5,0.5,0.5,0.5,0.5,0.5]"])
    d = sorted(_diff(got, _snap("bench_ref")))
    assert d == sorted([("name",), ("control", "backend"), ("control", "mit", "rate_hz"),
                        ("control", "mit", "kp"), ("control", "mit", "kd")])


# ---------------------------------------------------------------- 新 profile 回放不进 FAULT
def _consistent_world_client(tr, H):
    raw = np.asarray(tr.raw_deg_mm, np.float32)
    pad = np.vstack([raw, np.repeat(raw[-1:], H, 0)])
    return FakePolicyClient(lambda req: pad[req.tick:req.tick + H])


@pytest.mark.skipif(not REF_TRAJS_PASSING_LEGACY, reason="no qualifying 08-13 traj npz (set REALSTACK_TRAJ_DIR)")
@pytest.mark.parametrize("name", sorted(NEW_ONE_CHANGE))
def test_new_profiles_replay_ref_npz_without_fault(name, tmp_path):
    tr = load_legacy_traj(REF_TRAJS_PASSING_LEGACY[0])
    prof = load_profile(name)
    H = prof.control.horizon
    client = _consistent_world_client(tr, H)
    loop = build_replay_loop(tr, client, profile=prof, root=tmp_path)
    src = loop.parts.arbiter.sources[Source.POLICY]
    if prof.policy.executor != "sync":
        src.dispatcher.close()
        src.dispatcher = SyncDispatcher(client)  # 确定性: 预取下一拍到达
    assert loop.run(max_steps=len(tr.t) - 1) == "ok"
    assert loop.parts.safety_state.mode.value == "RUNNING"
    tel = np.load(loop.record.dir / "telemetry.npz")
    assert set(tel["source"].tolist()) == {"policy"}
    assert set(tel["safety_mode"].tolist()) == {"RUNNING"}
    if prof.policy.executor != "sync":
        assert len(client.requests) > len(tr.t) // H  # 确实在预取
    if name == "bench_ref_blend":  # 世界一致的假模型 + blend 延迟对齐 -> 与旧 SafetyFilter 逐帧一致
        # (prefetch = 旧 broker 语义, 整段硬切不丢过期步, 所以块内动作本就晚一段, 不做逐帧比较)
        sent = np.array([c[1] for c in loop.parts.hub.arm.commands if c[0] == "move_j"])
        np.testing.assert_allclose(np.rad2deg(sent), legacy_expected(tr)[: len(sent), :7], atol=1e-3)


# ---------------------------------------------------------------- SDK 关节限位透传 (默认关)
class LimSdk(FakeSdk):
    def __init__(self):
        super().__init__()
        self.lim_enabled = False

    def set_joint_limits_enabled(self, enabled):
        self.calls.append(("set_joint_limits_enabled", enabled))
        self.lim_enabled = enabled


def _capturing_factory(sdk, seen):
    def f(cfg, **kw):
        seen.append(kw)
        return sdk
    return f


def _cfg(**over):
    d = dict(vars(CFG))
    d.update(over)
    return NS(**d)


LIM_RAD = np.deg2rad(np.array([[-155, 155], [-103, 103], [-158, 158], [-58, 128], [-158, 158], [-42, 55],
                               [-98, 98]], float))


def test_sdk_joint_limits_dict_names_and_rad():
    d = sdk_joint_limits_dict(LIM_RAD)
    assert list(d) == [f"joint{i}" for i in range(1, 8)]
    assert d["joint4"] == pytest.approx([np.deg2rad(-58), np.deg2rad(128)])
    assert all(isinstance(v, list) and len(v) == 2 and all(type(x) is float for x in v) for v in d.values())


def test_default_off_factory_gets_no_kwargs_and_sdk_limits_untouched():
    sdk, seen = LimSdk(), []
    arm = NeroSdkArm(_cfg(sdk_joint_limits_from_safety=False), sdk_factory=_capturing_factory(sdk, seen),
                     clock=FakeClock(), joint_limits_rad=LIM_RAD)  # 关时即使给了也不透传
    arm.connect()
    assert seen == [{}]
    assert not any(isinstance(c, tuple) and c[0] == "set_joint_limits_enabled" for c in sdk.calls)


def test_cfg_without_flag_attribute_behaves_as_off():
    sdk, seen = LimSdk(), []
    NeroSdkArm(CFG, sdk_factory=_capturing_factory(sdk, seen), clock=FakeClock()).connect()
    assert seen == [{}]


@pytest.mark.parametrize("method", ["connect", "connect_readonly"])
def test_on_passes_same_limits_to_sdk_create_and_enables(method):
    sdk, seen = LimSdk(), []
    arm = NeroSdkArm(_cfg(sdk_joint_limits_from_safety=True), sdk_factory=_capturing_factory(sdk, seen),
                     clock=FakeClock(), joint_limits_rad=LIM_RAD)
    getattr(arm, method)()
    assert seen == [{"joint_limits": sdk_joint_limits_dict(LIM_RAD)}]
    assert sdk.lim_enabled is True
    i_en = sdk.calls.index(("set_joint_limits_enabled", True))
    assert i_en < sdk.calls.index("connect")  # 在任何运动指令之前


def test_on_without_limits_is_config_error():
    with pytest.raises(ConfigError, match="joint_limits"):
        NeroSdkArm(_cfg(sdk_joint_limits_from_safety=True), sdk_factory=lambda c, **k: LimSdk(), clock=FakeClock())


def test_on_rejects_bad_shape():
    with pytest.raises(ConfigError):
        NeroSdkArm(_cfg(sdk_joint_limits_from_safety=True), sdk_factory=lambda c, **k: LimSdk(),
                   clock=FakeClock(), joint_limits_rad=np.zeros((6, 2)))


def test_arm_extra_kwargs_default_empty_for_all_old_profiles():
    for n in OLD:
        assert arm_extra_kwargs(load_profile(n)) == {}


def test_arm_extra_kwargs_on_uses_safety_file_and_requires_home_inside(tmp_path):
    lim = tmp_path / "jl.yaml"
    lim.write_text("unit: deg\nlimits:\n" + "".join(f"  - [{lo}, {hi}]\n" for lo, hi in np.rad2deg(LIM_RAD)),
                   encoding="utf-8")
    p = load_profile("bench_ref", ["hardware.sdk_joint_limits_from_safety=true",
                                   f"safety.joint_limits_file={lim.as_posix()}"])
    kw = arm_extra_kwargs(p)
    np.testing.assert_allclose(kw["joint_limits_rad"], load_joint_limits(lim))
    # 旧出厂表 (joint_limits.yaml) 不含 SAFE_HOME (j2/j4/j7 超) -> 开透传即拒绝, 免得 SDK 夹住回 home
    from realstack.apps.replay import legacy_parity_overrides
    p2 = load_profile("bench_ref", ["hardware.sdk_joint_limits_from_safety=true", *legacy_parity_overrides()])
    home, _ = load_safe_home(p2.safe_home_file)
    assert np.any(home > load_joint_limits(p2.safety.joint_limits_file)[:, 1] + 1e-9) or \
        np.any(home < load_joint_limits(p2.safety.joint_limits_file)[:, 0] - 1e-9)
    with pytest.raises(ConfigError, match="safe_home"):
        arm_extra_kwargs(p2)
    # 生产表 (2026-11-11 固件限位已改为同一张表) 现在包含 SAFE_HOME -> 透传可开
    p3 = load_profile("bench_ref", ["hardware.sdk_joint_limits_from_safety=true"])
    np.testing.assert_allclose(arm_extra_kwargs(p3)["joint_limits_rad"],
                               load_joint_limits(p3.safety.joint_limits_file))


def test_measured_template_is_valid_limits_file_shape():
    t = PKG / "calib" / "joint_limits_measured.yaml.template"
    text = t.read_text(encoding="utf-8")
    assert "nero_data_ui" in text and "Follow" in text
    import yaml
    d = yaml.safe_load(text)
    assert d["unit"] == "deg" and np.asarray(d["limits"], float).shape == (7, 2)
