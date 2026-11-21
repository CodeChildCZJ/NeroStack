"""`realstack collect` 两种采集模式 + DAgger 接管运行 + 主臂读数进遥测 (Plan 3 Task 6)。

对标: record_b_raw / nero_data_ui 只读采集 (假 SDK 记录调用, 写调用一律抛) + LeRobot teleoperate 的 leader->follower
      转发; DAgger 回放 = assemble_loop(bench_ref_dagger) + FakeArm + 假主臂 + 脚本化按键 (KeyboardInterventionSource)。
差异: 全部假硬件。make_dagger_run() 产出的 run 目录供 T7 导出测试复用。
"""
from __future__ import annotations
from functools import partial

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from realstack.apps.collect import (COLLECT_KEYS, CollectFactories, CollectKeySource, CollectSession, EventRelay,
                                    LinkageRig, ReadOnlyNero, check_alignment, collect_main,
                                    drop_escape_sequences)
from realstack.apps.run import Factories, assemble_loop, main as run_main
from realstack.collect.base import CollectFrame, EmptyEpisodeError
from realstack.collect.recorder import EpisodeRecorder, RecState
from realstack.config.loader import load_profile, profile_snapshot
from realstack.core.clock import FakeClock, MonotonicClock
from realstack.core.errors import ConfigError, HardwareReadError
from realstack.core.events import ListSink, TickRecord
from realstack.core.types import ArmState, Source, Stamped
from realstack.eval.record import RunRecord
from realstack.flywheel.keyboard import KeyboardInterventionSource
from realstack.hw.fake.arm import FakeArm, FakeGripper
from realstack.hw.fake.camera import FakeCamera
from realstack.hw.session import HardwareSession
from realstack.perception.hub import SensorHub, snapshot_stamps
from realstack.policy.fake_client import FakePolicyClient as _FakePolicyClient

# D27 严格 (11-16): 这里的假 server 扮演已部署的 agilex_b8 服务, 必须在 metadata 里声明 wire_units
FakePolicyClient = partial(_FakePolicyClient, wire_units="deg_mm")

DEG = math.pi / 180.0
PY = sys.executable


# =========================================================================== 替身
class FakeLeader:
    """LeaderArm 替身: q / grip 可改; fail 非空 -> HardwareReadError。"""

    def __init__(self, q, grip=0.04, clock=None):
        self.q = np.asarray(q, np.float64)
        self.grip = grip
        self.fail: str | None = None
        self.clock = clock
        self.reads = 0

    def read(self):
        self.reads += 1
        if self.fail:
            raise HardwareReadError(self.fail)
        t = self.clock.now() if self.clock is not None else 0.0
        return Stamped(ArmState(q=self.q.copy(), gripper=self.grip, status={}), t_capture=t, t_receive=t,
                       seq=self.reads)


class ScriptKeys:
    """KeyReader 替身: 第 n 次 read_available() 返回 script[n] (默认空)。"""

    def __init__(self, script: dict | None = None, fn=None):
        self.script = dict(script or {})
        self.fn = fn
        self.n = 0
        self.closed = False

    def read_available(self):
        n, self.n = self.n, self.n + 1
        if self.fn is not None:
            return list(self.fn(n))
        return list(self.script.get(n, []))

    def close(self):
        self.closed = True


class FakeCtx:
    """pyAgxArm DriverContext 帧分发面 (同 test_can_sniffer.FakeCtx)。"""

    def __init__(self):
        self._parser_packet_fun_list = []

    def register_parser_packet_fun(self, cb):
        self._parser_packet_fun_list.append(cb)

    def dispatch(self, aid, data):
        for cb in list(self._parser_packet_fun_list):
            cb(NS(arbitration_id=aid, data=bytes(data), is_error_frame=False))


class StrictEffector:
    def __init__(self, sdk):
        self._sdk = sdk
        self.value = 0.031

    def get_gripper_status(self):
        self._sdk.calls.append("get_gripper_status")
        return NS(msg=NS(value=self.value))

    def __getattr__(self, name):  # move_gripper_m 等一切写调用
        def forbidden(*a, **k):
            self._sdk.forbidden.append(f"effector.{name}")
            raise AssertionError(f"firmware_linkage 不得调用 effector.{name}")
        return forbidden


class StrictReadOnlySdk:
    """firmware_linkage 假 SDK: 只放行 connect / init_effector / 读; 其余 (enable / move_* /
    _set_leader_follower_config / disconnect / set_* ...) 记录并抛。"""

    OPTIONS = NS(EFFECTOR=NS(AGX_GRIPPER="AGX"), MOTION_MODE=NS(J="J"))

    def __init__(self):
        self.calls: list[str] = []
        self.forbidden: list[str] = []
        self._ctx = FakeCtx()
        self.eff = StrictEffector(self)
        self._effector_kind = None   # = pyAgxArm 实例属性 (arm_driver_abstract.py:51-52)
        self._effector = None

    def connect(self):
        self.calls.append("connect")

    def init_effector(self, e):
        """= pyAgxArm: 每个实例只能 init 一次, 第二次 RuntimeError (arm_driver_abstract.py:163)。"""
        self.calls.append("init_effector")
        if self._effector_kind is not None:
            raise RuntimeError(f"effector already initialized: {self._effector_kind}")
        self._effector_kind = str(e).strip().lower()
        self._effector = self.eff
        return self.eff

    def get_joint_angles(self):
        self.calls.append("get_joint_angles")
        return NS(msg=[0.0] * 7)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def forbidden(*a, **k):
            self.forbidden.append(name)
            raise AssertionError(f"firmware_linkage 不得调用 {name}")
        return forbidden


def _i32(v):
    return int(v).to_bytes(4, "big", signed=True)


def feed_arm_frames(ctx: FakeCtx, leader_deg, leader_grip_mm, follower_rad):
    """按 T2 解码规则编码主臂 0x155-0x157/0x170/0x159 与从臂 0x251-0x257 帧。"""
    md = [round(d * 1000) for d in leader_deg]
    ctx.dispatch(0x155, _i32(md[0]) + _i32(md[1]))
    ctx.dispatch(0x156, _i32(md[2]) + _i32(md[3]))
    ctx.dispatch(0x157, _i32(md[4]) + _i32(md[5]))
    ctx.dispatch(0x170, _i32(md[6]))
    um = round(leader_grip_mm * 1000)
    ctx.dispatch(0x159, bytes([0, (um >> 16) & 0xFF, (um >> 8) & 0xFF, um & 0xFF]))
    for i, r in enumerate(follower_rad):
        ctx.dispatch(0x251 + i, b"\0\0\0\0" + _i32(round(r * 1000)))


class MemWriter:
    """内存写盘器 (同 EpisodeWriter 协议)。"""

    def __init__(self, block: threading.Event | None = None):
        self.frames: list[CollectFrame] = []
        self.episodes: list[list[CollectFrame]] = []
        self.begun: list[dict] = []
        self.block = block
        self.finalized = False

    def begin(self, meta):
        self.frames = []
        self.begun.append(dict(meta))

    def add(self, frame):
        self.frames.append(frame)

    def end(self, outcome, extra=None):
        if self.block is not None:
            self.block.wait(5.0)
        if not self.frames:
            raise EmptyEpisodeError("empty")
        self.episodes.append(self.frames)
        self.frames = []
        return Path(f"ep{len(self.episodes) - 1}")

    def discard(self):
        self.frames = []

    def finalize(self):
        self.finalized = True
        return {"episodes": len(self.episodes)}


def _cams(clock, h=48, w=64):
    blank = np.zeros((h, w, 3), np.uint8)
    cams = {n: FakeCamera(name=n, frames=[blank], clock=clock) for n in ("high", "wrist")}
    return cams


# =========================================================================== 配置 / profile
def test_collect_profiles_load_and_dagger_is_bench_ref_plus_three_flags():
    lk = load_profile("collect_linkage")
    sw = load_profile("collect_software")
    assert lk.collect.mode == "firmware_linkage" and sw.collect.mode == "software_teleop"
    assert lk.collect.writer == "lerobot16" and sw.collect.writer == "agilex_raw8"   # 11-11 czj: 软件遥操默认 B 格式
    assert lk.hardware.leader.enabled and lk.hardware.leader.source == "sdk_bus" and not lk.teleop.enabled
    assert sw.teleop.enabled and sw.hardware.leader.enabled
    # 2026-11-10 上机: 软件遥操 / DAgger 主臂单独 USB-CAN
    for pr in (sw, load_profile("bench_ref_dagger")):
        assert pr.hardware.leader.source == "standalone" and pr.hardware.leader.can_channel != pr.hardware.can_channel
    d = profile_snapshot(load_profile("bench_ref_dagger"))
    b = profile_snapshot(load_profile("bench_ref"))
    assert d["teleop"]["enabled"] and d["intervention"]["enabled"] and d["hardware"]["leader"]["enabled"]
    for snap in (d, b):
        snap.pop("name")
        snap["teleop"].pop("enabled")
        snap["intervention"].pop("enabled")
        for k in ("enabled", "source", "can_channel"):
            snap["hardware"]["leader"].pop(k)
        snap["safety"].pop("write_fault_stop_after")   # 11-10: 遥操类 profile 总线丢失即停 (bench_ref = None)
    assert d == b
    assert load_profile("bench_ref").collect is None  # 旧 profile 无 collect 段


def test_collect_cfg_mode_validated():
    with pytest.raises(ConfigError):
        load_profile("collect_linkage", ["collect.mode=bogus"])


# =========================================================================== firmware_linkage
def test_read_only_nero_has_no_write_surface():
    ro = ReadOnlyNero(NS(firmware="V112", can_interface="agx_cando", can_channel="0", speed_percent=30),
                      FakeClock(), sdk_factory=lambda cfg: StrictReadOnlySdk())
    for name in ("enable", "move_j", "move_js", "move_mit", "move_cpv", "set_speed_percent", "clear_errors",
                 "disconnect", "write", "recover"):
        assert not hasattr(ro, name), name


def _linkage_profile(tmp_path, writer="lerobot16", stale=100.0):
    return load_profile("collect_linkage", [f"hardware.leader.stale_s={stale}", f"collect.writer={writer}",
                                            f"collect.dataset_dir={(tmp_path / 'ds').as_posix()}"])


def test_linkage_rig_read_only_follower_and_leader_from_sniffed_frames():
    clock = FakeClock(10.0)
    sdk = StrictReadOnlySdk()
    prof = load_profile("collect_linkage", ["hardware.leader.stale_s=0.5"])
    rig = LinkageRig(prof, clock, sdk_factory=lambda cfg: sdk, cameras=_cams(clock))
    with rig:
        assert sdk.calls[:2] == ["connect", "init_effector"]
        assert rig.sniffer.mode == "sdk_hook"
        with pytest.raises(HardwareReadError):
            rig.follower()  # 从未收齐
        fq = np.arange(7) * 0.01
        feed_arm_frames(sdk._ctx, [1, 2, 3, 4, 5, 6, 7], 42.0, fq)
        f = rig.follower()
        np.testing.assert_allclose(f.q, fq)
        assert f.gripper == pytest.approx(0.031)  # 从臂夹爪 = SDK 读数 (copycat 修复)
        ld = rig.leader.read().value
        np.testing.assert_allclose(np.rad2deg(ld.q), [1, 2, 3, 4, 5, 6, 7], atol=1e-9)
        assert ld.gripper == pytest.approx(0.042)
        clock.advance(0.6)  # 帧停: 从臂 / 主臂都判陈旧
        with pytest.raises(HardwareReadError):
            rig.follower()
        with pytest.raises(HardwareReadError):
            rig.leader.read()
    assert sdk._ctx._parser_packet_fun_list == []  # 先摘嗅探回调
    assert sdk.forbidden == []
    assert "disconnect" not in sdk.calls


def test_linkage_requires_sdk_bus_leader():
    with pytest.raises(ConfigError, match="sdk_bus"):
        LinkageRig(load_profile("collect_linkage", ["hardware.leader.source=standalone"]), FakeClock(),
                   sdk_factory=lambda c: StrictReadOnlySdk(), cameras=_cams(FakeClock()))
    with pytest.raises(ConfigError, match="leader.enabled"):
        LinkageRig(load_profile("collect_linkage", ["hardware.leader.enabled=false"]), FakeClock(),
                   sdk_factory=lambda c: StrictReadOnlySdk(), cameras=_cams(FakeClock()))


LEADER_DEG = [12.5, 10.5, 13.0, 11.0, 11.96, 11.46, 12.0]


def _drive_linkage(tmp_path, writer_name, n_ticks=12, writer=None, leader_deg=LEADER_DEG):
    """space -> 录 n_ticks 拍 (线程自停) -> s 保存 -> esc。返回 (rc, sdk, holder)。"""
    sdk = StrictReadOnlySdk()
    holder = {}
    clock = MonotonicClock()

    def keys(n):
        sess = holder.get("sess")
        if sess is None:
            return []
        st = holder.setdefault("stage", 0)
        if st == 0:
            feed_arm_frames(sdk._ctx, leader_deg, 55.0, np.full(7, 0.2))
            holder["stage"] = 1
            return [" "]
        if st == 1 and not sess.busy and sess.state is not RecState.RECORDING:  # 开录被拒 (联动检查)
            holder["stage"] = 3
            return ["\x1b"]
        if st == 1 and sess.state is RecState.RECORDING and sess.recorder.join(0.0):  # 录制线程跑满 n_ticks 自停
            holder["frames"] = sess.recorder.frame_count
            holder["stage"] = 2
            return ["s"]
        if st == 2 and not sess.busy:
            holder["stage"] = 3
            return ["\x1b"]
        return []

    prof = _linkage_profile(tmp_path, writer_name)
    f = CollectFactories(clock=clock, keys=ScriptKeys(fn=keys), sdk_factory=lambda cfg: sdk,
                         cameras=lambda p, c: _cams(c, 480, 640), on_session=lambda s: holder.__setitem__("sess", s),
                         episode_max_ticks=n_ticks, writer=(lambda p, d: writer) if writer else None)
    rc = collect_main(["--profile", "collect_linkage", "--set", "hardware.leader.stale_s=100",
                       f"collect.writer={writer_name}", f"collect.dataset_dir={(tmp_path / 'ds').as_posix()}"], f)
    assert prof.collect.writer == writer_name
    return rc, sdk, holder


def test_collect_linkage_never_writes_and_lerobot_episode_frame_count(tmp_path):
    pytest.importorskip("lerobot")
    pytest.importorskip("av")
    rc, sdk, holder = _drive_linkage(tmp_path, "lerobot16", n_ticks=12)
    assert rc == 0
    assert sdk.forbidden == []  # 无 enable / move_* / _set_leader_follower_config / disconnect / 夹爪写
    assert set(sdk.calls) <= {"connect", "init_effector", "get_gripper_status"}
    assert "enable" not in sdk.calls and "disconnect" not in sdk.calls
    sess = holder["sess"]
    assert len(sess.saved) == 1 and holder["frames"] == 12
    ds = tmp_path / "ds"
    info = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["total_episodes"] == 1 and info["total_frames"] == 12
    import pandas as pd
    df = pd.read_parquet(sess.saved[0])
    assert len(df) == 12
    st = np.stack(df["observation.state"].to_numpy())
    ac = np.stack(df["action"].to_numpy())
    np.testing.assert_allclose(st[:, :7], np.rad2deg(0.2), atol=1e-4)            # state = 从臂实测
    np.testing.assert_allclose(st[:, 7], 31.0, atol=1e-4)                         # 从臂夹爪 (SDK 读数 mm)
    np.testing.assert_allclose(ac[:, :7], [LEADER_DEG] * 12, atol=1e-3)  # action = 主臂
    np.testing.assert_allclose(ac[:, 7], 55.0, atol=1e-3)
    side = [json.loads(x) for x in (ds / "meta" / "realstack_episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert side[0]["meta"]["collect_mode"] == "firmware_linkage"
    assert side[0]["meta"]["frames_written"] == 12
    assert side[0]["meta"]["leader_gripper_scale"] == 1.0 and side[0]["meta"]["action_label"] == "leader_raw"


def test_collect_linkage_mem_writer_meta_and_readonly(tmp_path):
    w = MemWriter()
    rc, sdk, holder = _drive_linkage(tmp_path, "lerobot16", n_ticks=7, writer=w)
    assert rc == 0 and sdk.forbidden == []
    assert len(w.episodes) == 1 and len(w.episodes[0]) == 7
    assert w.begun[0]["collect_mode"] == "firmware_linkage" and w.begun[0]["profile"] == "collect_linkage"
    assert w.finalized


# =========================================================================== CollectSession (按键)
def _rec(writer, clock=None, sink=None):
    clock = clock or MonotonicClock()
    leader = FakeLeader(np.zeros(7), clock=clock)
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    return EpisodeRecorder(cams, lambda: ArmState(q=np.zeros(7), gripper=0.01, status={}), leader, writer, clock,
                           sink=sink)


def test_session_keys_space_pause_resume_save_discard_and_save_does_not_block():
    gate = threading.Event()
    w = MemWriter(block=gate)
    say = []
    s = CollectSession(_rec(w), {"collect_mode": "firmware_linkage"}, say=say.append)
    assert COLLECT_KEYS[" "] == "toggle" and COLLECT_KEYS["\x08"] == COLLECT_KEYS["\x7f"] == "discard"
    s.handle(" ")
    assert s.state is RecState.RECORDING
    time.sleep(0.15)
    s.handle(" ")
    assert s.state is RecState.PAUSED
    s.handle(" ")
    assert s.state is RecState.RECORDING
    time.sleep(0.1)
    t0 = time.monotonic()
    s.handle("s")  # 写盘器卡住: handle 必须立刻返回
    assert time.monotonic() - t0 < 0.5
    assert s.busy
    s.handle(" ")  # 保存中: 只提示
    assert any("保存中" in m or "进行中" in m for m in say)
    gate.set()
    assert s.wait(5.0)
    assert s.state is RecState.IDLE and len(s.saved) == 1 and len(w.episodes) == 1
    assert w.begun[0]["collect_mode"] == "firmware_linkage"
    s.handle(" ")
    time.sleep(0.1)
    s.handle("\x7f")  # backspace (Linux)
    assert s.wait(5.0) and s.state is RecState.IDLE and len(w.episodes) == 1
    s.handle("\x1b")
    assert s.done
    s.close()


def test_session_esc_while_recording_saves_then_exits_and_empty_save_skips():
    w = MemWriter()
    say = []
    s = CollectSession(_rec(w), {"collect_mode": "x"}, say=say.append)
    s.handle("s")
    assert any("为空" in m for m in say)
    s.handle(" ")
    time.sleep(0.1)
    s.handle("\x1b")
    assert s.wait(5.0) and s.done and len(w.episodes) == 1
    s.close()


def test_drop_escape_sequences_keeps_lone_esc_only():
    assert drop_escape_sequences(["\x1b", "[", "A"]) == []
    assert drop_escape_sequences(["a", "\x1b", "O", "P", "s"]) == ["a", "s"]
    assert drop_escape_sequences(["\x1b", "[", "3", "~", " "]) == [" "]
    assert drop_escape_sequences(["\x1b"]) == ["\x1b"]


def test_collect_key_source_routes_collect_keys_and_maps_others():
    clock = FakeClock()
    w = MemWriter()
    relay = EventRelay(say=lambda m: None)
    s = CollectSession(_rec(w, MonotonicClock(), sink=relay), {}, say=lambda m: None)
    stopped = []
    sink = ListSink()
    src = CollectKeySource(ScriptKeys({0: ["h", " "], 1: ["\x1b"]}), load_profile("collect_software").intervention.keymap,
                           clock, session=s, relay=relay, sink=sink, on_done=lambda: stopped.append(1))
    evs = src.poll()
    assert [e.action for e in evs] == ["hold"] and s.state is RecState.RECORDING
    assert any(e.kind == "collect_state" for e in sink.events)  # 录制线程事件经队列转进循环 sink
    time.sleep(0.1)
    src.poll()
    assert s.wait(5.0)
    src.poll()
    assert stopped and len(w.episodes) == 1
    s.close()


# =========================================================================== software_teleop
def _sw_factories(tmp_path, leader_q_fn, leader_grip=0.042, writer=None, keys=None, holder=None, tau=50.0):
    clock = MonotonicClock()
    state = {}

    def session(profile, clk):
        arm = FakeArm(q0=np.full(7, 0.1), tau=tau, clock=clk)
        grip = FakeGripper(width0=0.04, tau=tau, clock=clk)
        state["arm"], state["grip"] = arm, grip
        return HardwareSession(arm, grip, _cams(clk))

    def leader(profile, arm, clk):
        ld = FakeLeader(leader_q_fn(arm.read().q), grip=leader_grip, clock=clk)
        state["leader"] = ld
        return ld, None

    f = CollectFactories(clock=clock, keys=keys or ScriptKeys(), session=session, leader=leader,
                         writer=(lambda p, d: writer) if writer is not None else None,
                         on_session=(lambda s: holder.__setitem__("sess", s)) if holder is not None else None)
    return f, state


def _sw_argv(tmp_path, *extra):
    return ["--profile", "collect_software", "--max-steps", "40", "--set",
            f"logging.root={(tmp_path / 'runs').as_posix()}", f"collect.dataset_dir={(tmp_path / 'ds').as_posix()}",
            *extra]


@pytest.mark.parametrize("bad", ["joint", "gripper", "unreadable"])
def test_collect_software_refuses_misaligned_start_and_never_moves(tmp_path, capsys, bad):
    if bad == "joint":
        f, st = _sw_factories(tmp_path, lambda q: q + np.r_[0, 0, 10 * DEG, 0, 0, 0, 0])
    elif bad == "gripper":
        f, st = _sw_factories(tmp_path, lambda q: q, leader_grip=0.07)  # 从臂 40 mm vs 主臂 70 mm
    else:
        f, st = _sw_factories(tmp_path, lambda q: q)
        orig = f.leader

        def broken(p, a, c):
            ld, sn = orig(p, a, c)
            ld.fail = "主臂帧停"
            return ld, sn
        f.leader = broken
    rc = collect_main(_sw_argv(tmp_path, "teleop.approach_on_start=false"), f)  # 慢速对齐关: 原拒绝语义
    assert rc == 3
    out = capsys.readouterr().out
    assert "拒绝启动" in out
    if bad == "joint":
        assert "j3" in out and "10.0" in out and "主臂摆到从臂" in out
    elif bad == "gripper":
        assert "夹爪主从差 30.0 mm" in out
    else:
        assert "主臂读不到" in out
    assert [c for c in st["arm"].commands if c[0].startswith("move")] == []  # 不回 home, 不朝主臂动
    assert st["grip"].commands == []
    run = next((tmp_path / "runs").iterdir())
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["end_status"] == "refused" and meta["collect_mode"] == "software_teleop"


def test_collect_software_forwards_leader_through_safety_and_state_is_follower(tmp_path):
    w = MemWriter()
    holder = {}
    off = np.r_[2, -1, 1.5, 0, 0.5, 0, -2] * DEG

    def keys(n):
        if n == 0:
            return [" "]
        if n == 30:
            return ["\x1b"]
        return []
    f, st = _sw_factories(tmp_path, lambda q: q + off, writer=w, keys=ScriptKeys(fn=keys), holder=holder)
    rc = collect_main(_sw_argv(tmp_path), f)
    assert rc == 0
    arm, leader = st["arm"], st["leader"]
    sent = [c[1] for c in arm.commands if c[0] == "move_j"]
    assert 25 <= len(sent) <= 40  # esc 后本拍结束即停
    for q in sent:  # 每拍下发 = 主臂读数 (偏差 < 8°/拍限速, 安全链原样放行)
        np.testing.assert_allclose(q, leader.q, atol=1e-12)
    writes = [c[1] for c in st["grip"].commands if c[0] == "write"]
    assert writes and all(g == pytest.approx(0.042) for g in writes)
    assert len(w.episodes) == 1 and len(w.episodes[0]) > 0
    for fr in w.episodes[0]:  # state = 从臂实测 (tau 大, 从臂几乎不动), action = 主臂
        np.testing.assert_allclose(fr.follower.q, 0.1, atol=2e-3)
        assert not np.allclose(fr.follower.q, leader.q)
        np.testing.assert_allclose(fr.leader.q, leader.q)
        assert fr.follower.gripper == pytest.approx(0.04, abs=1e-3) and fr.leader.gripper == 0.042
    assert w.begun[0]["collect_mode"] == "software_teleop"
    run = next((tmp_path / "runs").iterdir())
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["collect_mode"] == "software_teleop" and meta["end_status"] == "ok"
    tel = np.load(run / "telemetry.npz")
    assert set(tel["source"].tolist()) == {"teleop"}
    assert tel["extra_leader_q"].shape == (len(tel["tick"]), 7)
    kinds = [json.loads(x)["kind"] for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "episode_saved" in kinds and "collect_state" in kinds  # 录制事件转进 RunRecord


# =========================================================================== DAgger 回放
class TickDelayDispatcher:
    """非同步分发器替身: 结果在提交后第 delay 次 poll 才到 (确定性的 "后台推理" 延迟)。"""

    synchronous = False

    def __init__(self, client, delay: int):
        self.client, self.delay = client, delay
        self._req = None
        self._left = 0
        self.dead = False

    @property
    def busy(self):
        return self._req is not None

    @property
    def in_flight(self):
        return self._req is not None

    def submit(self, req, timeout_s=None):
        self._req, self._left = req, self.delay

    def poll(self):
        if self._req is None:
            return None
        if self._left > 0:
            self._left -= 1
            return None
        req, self._req = self._req, None
        return req, self.client.infer(req)

    def wait(self, timeout_s):
        return True

    def close(self):
        pass


def _chunk(rows=8, grip_mm=40.0):
    c = np.zeros((rows, 8), np.float32)
    c[:, 0] = 1.0
    c[:, 7] = grip_mm
    return c


def make_dagger_run(root: Path, n_ticks: int = 200, t_tick: int = 50, b_tick: int = 120, dispatch_delay=None,
                    video: bool = False, cam_frames: dict | None = None):
    """bench_ref_dagger 回放: FakeArm + 假主臂 + 脚本化按键 (第 t_tick 拍 t, 第 b_tick 拍 b) -> RunRecord 目录。
    T7 导出测试复用 (video=True 写 video.mp4; cam_frames={high: [BGR...], wrist: [...]} 逐拍循环给图)。
    返回 (run_dir, loop, leader)。"""
    clock = FakeClock()
    prof = load_profile("bench_ref_dagger")
    arm = FakeArm(clock=clock)
    grip = FakeGripper(width0=0.04, clock=clock)
    cams = _cams(clock) if cam_frames is None else {
        n: FakeCamera(name=n, frames=cam_frames[n], clock=clock) for n in ("high", "wrist")}
    for c in cams.values():
        c.open()
    leader = FakeLeader(np.r_[1.5, 0.5, 0, -0.5, 0, 0.5, 0] * DEG, grip=0.043, clock=clock)
    keys = KeyboardInterventionSource(prof.intervention.keymap, reader=ScriptKeys({t_tick: ["t"], b_tick: ["b"]}),
                                      clock=clock)
    rec = RunRecord(Path(root), "dagger_replay", profile_snapshot(prof), video=video, fps=prof.control.hz,
                    clock=clock, extra_meta={"collect_mode": "policy"})
    client = FakePolicyClient([_chunk()], clock=clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=client, clock=clock, record=rec,
                         intervention=keys, probe=False, stale_after_s=float("inf"), leader=leader)
    if dispatch_delay is not None:
        loop.parts.arbiter.sources[Source.POLICY].dispatcher = TickDelayDispatcher(client, dispatch_delay)
    status = loop.run(max_steps=n_ticks)
    assert status == "ok"
    return rec.dir, loop, leader


def _runs(seq):
    out = []
    for s in seq:
        if out and out[-1][0] == s:
            out[-1][1] += 1
        else:
            out.append([s, 1])
    return [tuple(x) for x in out]


def test_dagger_replay_t50_b120_source_sequence_and_leader_columns(tmp_path):
    run, loop, leader = make_dagger_run(tmp_path)
    tel = np.load(run / "telemetry.npz")
    src = tel["source"].tolist()
    # sync 分发 (bench_ref): handback 当拍同步出新块 -> 无饥饿拍, = brief 的序列
    assert _runs(src) == [("policy", 50), ("blend", 15), ("teleop", 55), ("blend", 15), ("policy", 65)]
    assert set(tel["safety_mode"].tolist()) == {"RUNNING"}
    lq = tel["extra_leader_q"]
    assert lq.shape == (200, 7)
    np.testing.assert_allclose(lq, np.tile(leader.q, (200, 1)))
    np.testing.assert_allclose(tel["extra_leader_grip"], 0.043)
    np.testing.assert_allclose(tel["safe_q"][65:120], np.tile(leader.q, (55, 1)), atol=1e-12)  # 接管段 = 主臂
    assert "stamp_leader" in tel.files
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["collect_mode"] == "policy"
    kinds = [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    sw = [e for e in kinds if e["kind"] == "source_switch"]
    assert [(e["tick"], e["data"]["to"], e["data"]["blend_ticks"]) for e in sw] == [(50, "teleop", 15),
                                                                                    (120, "policy", 15)]


def test_dagger_replay_threaded_handback_holds_while_starved_then_blends(tmp_path):
    """非同步分发 (P2-R3 / T5): handback 后新块未到的拍 = starved (HOLD 在 from 目标, 混合权重不前进),
    块到后才 blend×15, 再 policy。饥饿拍数 >= 分发延迟: 接管前在途的旧请求 (reset 后结果丢弃) 要先跑完,
    分发器 busy 期间不能提交新请求 (= 真 ThreadDispatcher 单在途请求语义)。"""
    run, loop, leader = make_dagger_run(tmp_path, dispatch_delay=3)
    tel = np.load(run / "telemetry.npz")
    src = tel["source"].tolist()
    seg = _runs(src[120:])
    assert seg[0][0] == "starved" and seg[0][1] >= 4  # 提交拍 + 3 次 poll 延迟 (+ 旧在途请求)
    assert seg[1][0] == "blend"
    first_policy = 120 + src[120:].index("policy")
    assert src[120:first_policy].count("blend") == 15  # 混合按拍计, 饥饿拍不推进权重
    assert set(src[120:first_policy]) == {"starved", "blend"}
    assert _runs(src[50:120]) == [("blend", 15), ("teleop", 55)]
    k = seg[0][1]
    np.testing.assert_allclose(tel["safe_q"][120:120 + k], np.tile(tel["safe_q"][119], (k, 1)), atol=1e-12)
    kinds = [json.loads(x)["kind"] for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert kinds.count("handback_waiting") == 1


def test_handback_blend_interrupted_by_starvation_never_steps_backwards(tmp_path):
    """T6 fix round 1 (arbiter): 混合中途饥饿保持最后实际下发目标 (q + 夹爪), 不回跳到混合起点。"""
    run, loop, leader = make_dagger_run(tmp_path, dispatch_delay=3)
    tel = np.load(run / "telemetry.npz")
    src = tel["source"].tolist()
    first_policy = 120 + src[120:].index("policy")
    seg = src[120:first_policy]
    blend_idx = [i for i, x in enumerate(seg) if x == "blend"]
    assert "starved" in seg[blend_idx[0]:blend_idx[-1]]  # 确有"混合中途饥饿"
    j1 = tel["safe_q"][119:first_policy + 1, 0]  # 主臂 j1 = 1.5° -> 策略 1.0°: 单调不增
    assert np.all(np.diff(j1) <= 1e-12), np.rad2deg(j1).round(3).tolist()
    g = tel["safe_grip"][119:first_policy + 1]  # 主臂 43 mm -> 策略 40 mm: 只变一次, 不来回开合
    assert int(np.count_nonzero(np.diff(g))) == 1, (g * 1000).round(2).tolist()


def test_old_profile_run_has_no_extra_columns_and_tickrecord_extra_default_empty(tmp_path):
    clock = FakeClock()
    prof = load_profile("bench_ref")
    arm, grip = FakeArm(clock=clock), FakeGripper(width0=0.04, clock=clock)
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    rec = RunRecord(tmp_path, "old", profile_snapshot(prof), video=False, fps=30.0, clock=clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=FakePolicyClient([_chunk()], clock=clock),
                         clock=clock, record=rec, probe=False, stale_after_s=float("inf"))
    assert loop.parts.hub.leader is None and Source.TELEOP not in loop.parts.arbiter.sources
    loop.run(max_steps=10)
    tel = np.load(rec.dir / "telemetry.npz")
    assert not [k for k in tel.files if k.startswith("extra_")]
    assert sorted(tel.files) == sorted(
        ["tick", "t", "state_q", "state_grip", "model_action", "target_q", "target_grip", "safe_q", "safe_grip",
         "chunk_id", "chunk_index", "infer_ms", "loop_dt", "source", "safety_mode", "safety_changes",
         "stamp_arm", "stamp_cam_high", "stamp_cam_wrist", "seq_cam_high", "seq_cam_wrist"])
    assert "collect_mode" not in json.loads((rec.dir / "meta.json").read_text(encoding="utf-8"))
    r = TickRecord(tick=0, t=0.0, state_q=np.zeros(7), state_grip=None, model_action=None, target_q=np.zeros(7),
                   target_grip=None, safe_q=np.zeros(7), safe_grip=None, source="policy", chunk_id=-1,
                   chunk_index=-1, infer_ms=0.0, loop_dt=0.0, safety_mode="RUNNING", safety_changes=[])
    assert r.extra == {}


def test_record_extra_columns_scalar_array_and_missing_nan(tmp_path):
    clock = FakeClock()
    rec = RunRecord(tmp_path, "x", {}, video=False, fps=30.0, clock=clock)

    def tr(k, extra):
        r = TickRecord(tick=k, t=float(k), state_q=np.zeros(7), state_grip=None, model_action=None,
                       target_q=np.zeros(7), target_grip=None, safe_q=np.zeros(7), safe_grip=None, source="policy",
                       chunk_id=-1, chunk_index=-1, infer_ms=0.0, loop_dt=0.0, safety_mode="RUNNING",
                       safety_changes=[])
        r.extra = extra
        return r
    rec.log_tick(tr(0, {"a": 1.0, "v": np.array([1.0, 2.0, 3.0])}))
    rec.log_tick(tr(1, {}))
    rec.log_tick(tr(2, {"a": 3.0, "v": [4, 5, 6]}))
    rec.close("ok")
    tel = np.load(rec.dir / "telemetry.npz")
    np.testing.assert_array_equal(tel["extra_a"], [1.0, np.nan, 3.0])
    assert tel["extra_v"].shape == (3, 3) and tel["extra_v"].dtype == np.float64
    np.testing.assert_array_equal(tel["extra_v"], [[1, 2, 3], [np.nan] * 3, [4, 5, 6]])


def test_hub_leader_snapshot_unreadable_is_none_and_not_a_fault():
    clock = FakeClock()

    class Faults:
        def __init__(self):
            self.fails = 0

        def ok(self):
            pass

        def fail(self, d=""):
            self.fails += 1
            return self.fails
    af = Faults()
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    ld = FakeLeader(np.ones(7) * 0.1, grip=0.03, clock=clock)
    hub = SensorHub(FakeArm(clock=clock), FakeGripper(clock=clock), cams, clock, arm_faults=af,
                    cam_faults={n: Faults() for n in cams}, leader=ld)
    s = hub.snapshot(0)
    np.testing.assert_allclose(s.leader.value.q, 0.1)
    assert snapshot_stamps(s)[0]["leader"] == s.leader.t_capture
    ld.fail = "stale"
    s = hub.snapshot(1)
    assert s.leader is None and af.fails == 0
    assert "leader" not in snapshot_stamps(s)[0]
    hub2 = SensorHub(FakeArm(clock=clock), FakeGripper(clock=clock), cams, clock, arm_faults=af,
                     cam_faults={n: Faults() for n in cams})
    assert hub2.snapshot(0).leader is None


def test_dagger_leader_lost_mid_run_records_nan_and_goes_hold(tmp_path):
    clock = FakeClock()
    prof = load_profile("bench_ref_dagger")
    arm, grip = FakeArm(clock=clock), FakeGripper(width0=0.04, clock=clock)
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    leader = FakeLeader(np.zeros(7), grip=0.04, clock=clock)

    class Keys:
        n = 0

        def read_available(self):
            Keys.n += 1
            if Keys.n == 6:
                leader.fail = "主臂断电"
            return ["t"] if Keys.n == 3 else []
    rec = RunRecord(tmp_path, "lost", profile_snapshot(prof), video=False, fps=30.0, clock=clock)
    loop = assemble_loop(prof, arm=arm, gripper=grip, cameras=cams, client=FakePolicyClient([_chunk()], clock=clock),
                         clock=clock, record=rec, probe=False, stale_after_s=float("inf"), leader=leader,
                         intervention=KeyboardInterventionSource(prof.intervention.keymap, reader=Keys(), clock=clock))
    assert loop.run(max_steps=15) == "hold"
    tel = np.load(rec.dir / "telemetry.npz")
    assert np.isnan(tel["extra_leader_q"][6:]).all() and not np.isnan(tel["extra_leader_q"][:5]).any()
    assert np.isnan(tel["extra_leader_grip"][6:]).all()


def test_assemble_loop_teleop_needs_leader_and_client_none_needs_teleop():
    clock = FakeClock()
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    kw = dict(arm=FakeArm(clock=clock), gripper=FakeGripper(clock=clock), cameras=cams, clock=clock, probe=False)
    with pytest.raises(ConfigError, match="主臂"):
        assemble_loop(load_profile("bench_ref_dagger"), client=FakePolicyClient([_chunk()]), **kw)
    with pytest.raises(ConfigError, match="teleop"):
        assemble_loop(load_profile("bench_ref"), client=None, **kw)
    lp = assemble_loop(load_profile("collect_software"), client=None, leader=FakeLeader(np.zeros(7)), home=False, **kw)
    assert lp.parts.arbiter.active is Source.TELEOP and Source.POLICY not in lp.parts.arbiter.sources


def test_check_alignment_messages():
    prof = load_profile("collect_software")
    from realstack.policy.teleop import teleop_source_from_profile
    ld = FakeLeader(np.zeros(7), grip=0.04)
    tel = teleop_source_from_profile(ld, prof, ListSink())
    snap = NS(arm=NS(value=ArmState(q=np.full(7, 1 * DEG), gripper=0.045, status={})))
    ok, msg = check_alignment(tel, snap, prof)
    assert ok and "OK" in msg
    snap = NS(arm=NS(value=ArmState(q=np.r_[0, 0, 0, 0, 0, 6 * DEG, 0], gripper=0.04, status={})))
    ok, msg = check_alignment(tel, snap, prof)
    assert not ok and "j6" in msg
    snap = NS(arm=NS(value=ArmState(q=np.zeros(7), gripper=None, status={})))
    ok, msg = check_alignment(tel, snap, prof)
    assert not ok and "夹爪读数缺失" in msg


# =========================================================================== run.main (DAgger 上机入口)
def test_run_main_dagger_builds_leader_and_stops_sniffer_before_release(tmp_path):
    clock_holder = {}
    order = []

    class Arm(FakeArm):
        def release(self):
            order.append("release")
            super().release()

    def session(profile, dry_run):
        clock = MonotonicClock()
        blank = np.zeros((480, 640, 3), np.uint8)
        return HardwareSession(Arm(clock=clock), FakeGripper(width0=0.04, clock=clock),
                               {c.name: FakeCamera(name=c.name, frames=[blank], clock=clock)
                                for c in profile.hardware.cameras})

    class Sniffer:
        def stop(self):
            order.append("sniffer.stop")

    def leader(profile, arm, clock):
        clock_holder["leader"] = FakeLeader(arm.read().q, grip=0.04, clock=clock)
        return clock_holder["leader"], Sniffer()

    f = Factories(session=session, client=lambda p: FakePolicyClient([_chunk()]), leader=leader)
    status = run_main(["--profile", "bench_ref_dagger", "--max-steps", "5", "--tag", "dg", "--set",
                       f"logging.root={tmp_path.as_posix()}", "logging.video=false", "intervention.enabled=false"], f)
    assert status == "ok"
    assert order == ["sniffer.stop", "release"]
    run = next(tmp_path.iterdir())
    assert json.loads((run / "meta.json").read_text(encoding="utf-8"))["collect_mode"] == "policy"
    tel = np.load(run / "telemetry.npz")
    assert tel["extra_leader_q"].shape == (5, 7)


def test_collect_help_survives_gbk():
    env = {**os.environ, "PYTHONIOENCODING": "gbk"}
    r = subprocess.run([PY, "-m", "realstack", "collect", "--help"], capture_output=True, env=env)
    assert r.returncode == 0, r.stderr.decode("gbk", "replace")
    r.stdout.decode("gbk")
    r = subprocess.run([PY, "-m", "realstack", "--help"], capture_output=True, env=env)
    assert "collect" in r.stdout.decode("gbk")


# =========================================================================== fix round 1
def test_linkage_refuses_rec_start_when_firmware_linkage_looks_off(tmp_path, capsys):
    w = MemWriter()
    rc, sdk, holder = _drive_linkage(tmp_path, "lerobot16", writer=w, leader_deg=[10, -20, 30, -40, 50, -60, 70])
    assert rc == 0 and sdk.forbidden == []
    assert w.begun == [] and w.episodes == []  # 从未开录
    out = capsys.readouterr().out
    assert "拒绝开录" in out and "固件主从联动是关着的" in out and "nero_data_ui" in out


def test_linkage_connect_failure_leaves_no_dataset_dir(tmp_path):
    class BadSdk(StrictReadOnlySdk):
        def connect(self):
            raise RuntimeError("CAN 打不开")
    f = CollectFactories(clock=FakeClock(), keys=ScriptKeys(), sdk_factory=lambda cfg: BadSdk(),
                         cameras=lambda p, c: _cams(c))
    with pytest.raises(Exception):
        collect_main(["--profile", "collect_linkage", "--set", f"collect.dataset_dir={(tmp_path / 'ds').as_posix()}"],
                     f)
    assert not (tmp_path / "ds").exists()


class MovingLeader(FakeLeader):
    """主臂随时间匀速移动 (j1 每秒 +6°)。"""

    def __init__(self, q, grip, clock):
        super().__init__(q, grip=grip, clock=clock)
        self.t0 = clock.now()

    def read(self):
        st = super().read()
        q = self.q + np.r_[6 * DEG * (self.clock.now() - self.t0), 0, 0, 0, 0, 0, 0]
        return Stamped(ArmState(q=q, gripper=self.grip, status={}), t_capture=st.t_capture,
                       t_receive=st.t_receive, seq=st.seq)


def test_software_teleop_records_only_while_teleop_not_during_hold(tmp_path):
    w = MemWriter()
    holder = {}
    hold_n = 15

    def keys(n):
        return {0: [" "], hold_n: ["h"], 32: ["\x1b"]}.get(n, [])
    f, st = _sw_factories(tmp_path, lambda q: q, writer=w, keys=ScriptKeys(fn=keys), holder=holder, tau=0.05)
    orig = f.leader

    def moving(p, a, c):
        ld = MovingLeader(a.read().q, 0.042, c)
        st["leader"] = ld
        return ld, None
    f.leader = moving
    assert orig is not None
    rc = collect_main(_sw_argv(tmp_path), f)
    run = next((tmp_path / "runs").iterdir())
    tel = np.load(run / "telemetry.npz")
    src = tel["source"].tolist()
    assert "hold" in src
    t_hold = float(tel["t"][src.index("hold")])
    frames = w.episodes[0]
    assert frames and holder["sess"].recorder is not None
    assert max(fr.t for fr in frames) < t_hold + 2.0 / 30  # HOLD 起 (允许 1 拍闸门延迟) 无帧
    side = [e for e in (json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines())
            if e["kind"] == "episode_saved"]
    assert side and side[0]["data"]["skip_counts"].get("not_teleop", 0) > 0
    assert rc in (0, 1)


def test_collect_key_exception_does_not_kill_teleop_loop(tmp_path, capsys):
    class BadBegin(MemWriter):
        def begin(self, meta):
            raise OSError("磁盘满")
    w = BadBegin()

    def keys(n):
        return {0: [" "], 20: ["\x1b"]}.get(n, [])
    f, st = _sw_factories(tmp_path, lambda q: q, writer=w, keys=ScriptKeys(fn=keys))
    rc = collect_main(_sw_argv(tmp_path), f)
    assert rc == 0
    assert "按键 toggle 处理失败" in capsys.readouterr().out
    run = next((tmp_path / "runs").iterdir())
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["end_status"] == "ok" and meta["n_ticks"] >= 20
    kinds = [json.loads(x)["kind"] for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "collect_key_error" in kinds or "begin_failed" in kinds
    assert len([c for c in st["arm"].commands if c[0] == "move_j"]) >= 20  # 循环照常转发


def test_label_meta_scale_and_collect_mode_in_episode_and_runrecord(tmp_path):
    w = MemWriter()

    def keys(n):
        return {0: [" "], 10: ["\x1b"]}.get(n, [])
    f, st = _sw_factories(tmp_path, lambda q: q, writer=w, keys=ScriptKeys(fn=keys))
    assert collect_main(_sw_argv(tmp_path, "teleop.leader_gripper_scale=0.8"), f) == 0
    assert w.begun[0]["leader_gripper_scale"] == 0.8 and w.begun[0]["collect_mode"] == "software_teleop"
    assert w.begun[0]["action_label"] == "leader_raw"
    run = next((tmp_path / "runs").iterdir())
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["leader_gripper_scale"] == 0.8 and meta["collect_mode"] == "software_teleop"


def test_software_exit_prints_firmware_linkage_still_off(tmp_path, capsys):
    f, st = _sw_factories(tmp_path, lambda q: q, keys=ScriptKeys({3: ["\x1b"]}), writer=MemWriter())
    collect_main(_sw_argv(tmp_path), f)
    assert "固件联动仍关闭" in capsys.readouterr().out


def test_banner_says_esc_saves():
    from realstack.apps.collect import BANNER
    assert "ESC 保存并退出 (不要的先 BACKSPACE)" in BANNER


# =========================================================================== fix round 2: 录制中联动监视
def _watch_rec(watch, clock):
    leader = FakeLeader(np.zeros(7), grip=0.04, clock=clock)
    fol = {"q": np.zeros(7)}
    cams = _cams(clock)
    for c in cams.values():
        c.open()
    w = MemWriter()
    rec = EpisodeRecorder(cams, lambda: ArmState(q=fol["q"].copy(), gripper=0.03, status={}), leader, w, clock,
                          frame_check=watch)
    rec.start({}, run_thread=False)
    return rec, w, leader, fol


def _tick(rec, clock):
    clock.advance(1 / 30)
    return rec.tick(clock.now())


def test_linkage_watch_skips_after_n_frames_warns_once_and_requests_pause(capsys):
    from realstack.apps.collect import LinkageWatch
    clock = FakeClock(10.0)
    sink = ListSink()
    watch = LinkageWatch(15.0, 15, sink=sink, clock=clock)
    rec, w, leader, fol = _watch_rec(watch, clock)
    for _ in range(10):  # 对齐静止
        assert _tick(rec, clock) is None
    reasons = []
    for k in range(25):  # 主臂动, 从臂冻住 (联动关)
        leader.q = np.r_[(k + 1) * 2.0 * DEG, 0, 0, 0, 0, 0, 0]
        reasons.append(_tick(rec, clock))
    over = [k for k in range(25) if (k + 1) * 2.0 > 15.0]  # 发散帧 (> 15°)
    first = over[0]
    assert reasons[first:first + 14] == [None] * 14      # 触发前 N-1 帧仍写入 (文档化)
    assert reasons[first + 14] == "linkage_diverged"       # 第 N 帧起跳过
    assert all(r == "linkage_diverged" for r in reasons[first + 14:])
    assert rec.skip_counts["linkage_diverged"] == 25 - (first + 14)
    assert len(w.frames) == 10 + first + 14
    assert watch.take_pause_request() is True and watch.take_pause_request() is False
    assert len([e for e in sink.events if e.kind == "linkage_diverged"]) == 1
    assert "从臂没跟主臂: 固件联动可能关着" in capsys.readouterr().out
    leader.q = np.zeros(7)  # 回到容差内: 计数清零, 恢复写帧
    assert _tick(rec, clock) is None


def test_linkage_watch_normal_lag_up_to_8deg_never_triggers():
    from realstack.apps.collect import LinkageWatch
    clock = FakeClock(10.0)
    watch = LinkageWatch(15.0, 15, clock=clock)
    rec, w, leader, fol = _watch_rec(watch, clock)
    for k in range(120):  # 快速往返拖动, 从臂滞后 0..8°
        lag = 8.0 * abs(math.sin(k / 6.0))
        base = 40.0 * math.sin(k / 10.0)
        leader.q = np.r_[base, base / 2, 0, 0, 0, 0, 0] * DEG
        fol["q"] = np.r_[base - lag, base / 2 - lag / 2, 0, 0, 0, 0, 0] * DEG
        assert _tick(rec, clock) is None
    assert "linkage_diverged" not in rec.skip_counts and not watch.triggered and len(w.frames) == 120


def test_collect_linkage_auto_pauses_when_follower_stops_following(tmp_path, capsys):
    sdk = StrictReadOnlySdk()
    holder = {}
    w = MemWriter()

    def keys(n):
        sess = holder.get("sess")
        if sess is None:
            return []
        st = holder.setdefault("stage", 0)
        if st == 0:
            feed_arm_frames(sdk._ctx, LEADER_DEG, 55.0, np.full(7, 0.2))
            holder["stage"] = 1
            return [" "]
        if st == 1 and sess.state is RecState.RECORDING and sess.recorder.frame_count >= 5:
            moved = list(LEADER_DEG)
            moved[0] += 40.0  # 主臂 j1 拖走 40°, 从臂不跟 (联动关)
            feed_arm_frames(sdk._ctx, moved, 55.0, np.full(7, 0.2))
            holder["t_div"] = time.monotonic()
            holder["frames_at_div"] = sess.recorder.frame_count
            holder["stage"] = 2
            return []
        if st == 2 and sess.state is RecState.PAUSED:
            holder["paused_frames"] = sess.recorder.frame_count
            holder["skips"] = sess.recorder.skip_counts
            holder["stage"] = 3
            return ["\x08"]
        if st == 2 and time.monotonic() - holder["t_div"] > 5.0:
            holder["stage"] = 3
            return ["\x1b"]
        if st == 3 and not sess.busy:
            holder["stage"] = 4
            return ["\x1b"]
        return []
    f = CollectFactories(clock=MonotonicClock(), keys=ScriptKeys(fn=keys), sdk_factory=lambda cfg: sdk,
                         cameras=lambda p, c: _cams(c), on_session=lambda s: holder.__setitem__("sess", s),
                         writer=lambda p, d: w)
    rc = collect_main(["--profile", "collect_linkage", "--set", "hardware.leader.stale_s=100",
                       f"collect.dataset_dir={(tmp_path / 'ds').as_posix()}"], f)
    assert rc == 0 and sdk.forbidden == []
    assert "paused_frames" in holder, "未自动暂停"
    assert holder["paused_frames"] - holder["frames_at_div"] <= 15 - 1 + 1  # 触发前至多 N-1 帧 (+1 拍时序余量)
    assert holder["skips"].get("linkage_diverged", 0) >= 1
    out = capsys.readouterr().out
    assert "从臂没跟主臂: 固件联动可能关着" in out and "AUTO PAUSE" in out
    assert w.episodes == []  # 操作员按 backspace 丢弃


def test_linkage_watch_rearms_and_pause_request_is_atomic():
    """T6 follow-up: 回到容差内后重新上膛 (第二次发散也请求暂停); 暂停请求用 Event, 取走一次后清零。"""
    import numpy as _np
    from realstack.apps.collect import LinkageWatch
    from realstack.core.types import ArmState
    said = []
    w = LinkageWatch(tol_deg=15.0, n=3, say=said.append)
    ok = ArmState(q=_np.zeros(7), gripper=0.0, status={})
    far = ArmState(q=_np.r_[_np.deg2rad(30.0), _np.zeros(6)], gripper=0.0, status={})
    for _ in range(3):
        w(far, ok)
    assert w.take_pause_request() is True and w.take_pause_request() is False
    w(ok, ok)                                   # 回到容差内 -> 重新上膛
    for _ in range(3):
        w(far, ok)
    assert w.take_pause_request() is True and len(said) == 2


# =========================================================================== T8 fix round 1
def test_read_only_nero_reconnect_on_same_robot_keeps_gripper():
    """pyAgxArm init_effector 每实例一次: 同一 SDK robot 第二次 connect 仍读得到从臂夹爪 (否则 copycat)。"""
    sdk = StrictReadOnlySdk()
    cfg = NS(firmware="V112", can_interface="agx_cando", can_channel="0", speed_percent=30)
    said = []
    for _ in range(2):
        ro = ReadOnlyNero(cfg, FakeClock(), sdk_factory=lambda c: sdk, say=said.append)
        ro.connect()
        assert ro.read_gripper() == pytest.approx(0.031)
        ro.release()
    assert said == [] and sdk.forbidden == [] and sdk.calls.count("init_effector") == 1


def test_follower_gripper_guard_refuses_and_warns_once():
    from realstack.apps.collect import FollowerGripperGuard, LinkageWatch, chain_frame_checks
    sink, said = ListSink(), []
    g = FollowerGripperGuard(sink=sink, say=said.append, clock=FakeClock())
    lead = ArmState(q=np.zeros(7), gripper=0.04, status={})
    ok = ArmState(q=np.zeros(7), gripper=0.03, status={})
    bad = ArmState(q=np.zeros(7), gripper=None, status={})
    assert g(lead, ok) is None
    assert g(lead, bad) == g(lead, bad) == "follower_gripper_missing"
    assert len(said) == 1 and [e.kind for e in sink.events] == ["follower_gripper_missing"]
    g.reset()
    g(lead, bad)
    assert len(said) == 2
    w = LinkageWatch(15.0, 2, say=lambda m: None)
    chk = chain_frame_checks(w, FollowerGripperGuard(say=lambda m: None))
    far = ArmState(q=np.full(7, 1.0), gripper=0.04, status={})
    assert chk(far, bad) == "follower_gripper_missing" and w.run == 1   # 链上每个检查都调到 (计数不被短路)
    assert chk(far, bad) == "linkage_diverged"


def test_run_linkage_refuses_frames_without_follower_gripper(tmp_path):
    """run_linkage 接了 FollowerGripperGuard: 从臂夹爪读不到 -> 一帧都不写 (不回退主臂 = 不 copycat)。"""
    class NoGripSdk(StrictReadOnlySdk):
        def __init__(self):
            super().__init__()
            self.eff.get_gripper_status = lambda: None

    sdk = NoGripSdk()
    w = MemWriter()
    clock = FakeClock()
    from realstack.apps.collect import FollowerGripperGuard, chain_frame_checks
    prof = _linkage_profile(tmp_path)
    rig = LinkageRig(prof, clock, sdk_factory=lambda cfg: sdk, cameras=_cams(clock))
    with rig:
        feed_arm_frames(sdk._ctx, [0.0] * 7, 40.0, [0.0] * 7)
        rec = EpisodeRecorder(rig.cameras, rig.follower, rig.leader, w, clock, fps=30,
                              frame_check=chain_frame_checks(FollowerGripperGuard(say=lambda m: None)))
        rec.start({}, run_thread=False)
        for _ in range(3):
            clock.advance(1 / 30)
            feed_arm_frames(sdk._ctx, [0.0] * 7, 40.0, [0.0] * 7)
            assert rec.tick(clock.now()) == "follower_gripper_missing"
    assert w.frames == []
    src = Path(__import__("realstack.apps.collect", fromlist=["x"]).__file__).read_text(encoding="utf-8")
    assert "frame_check=chain_frame_checks(watch, grip_guard)" in src   # run_linkage 真接上了


def test_linkage_check_function_single_read_is_instant():
    from realstack.apps.collect import linkage_check
    clock = FakeClock()
    lead = FakeLeader(np.zeros(7), clock=clock)
    ok, msg = linkage_check(lead, lambda: ArmState(q=np.zeros(7), gripper=None, status={}), clock, 5.0, n=1)
    assert ok and clock.now() == 0.0
    ok, msg = linkage_check(lead, lambda: ArmState(q=np.full(7, 0.5), gripper=None, status={}), clock, 5.0, n=1)
    assert not ok and "拒绝开录" in msg and clock.now() == 0.0


def test_software_teleop_refuses_frames_without_follower_gripper(tmp_path, capsys, monkeypatch):
    """final fix wave #1: software_teleop 也接 FollowerGripperGuard —— follower_reader 读不到从臂夹爪 (None) 的帧
    一帧不写 (写盘器不回退主臂 = 不 copycat), 计入 follower_gripper_missing, 每 episode 只告警一次。"""
    import realstack.apps.collect as C
    orig = C.follower_reader

    def no_grip_reader(arm, gripper):
        inner = orig(arm, gripper)

        def read():
            st = inner()
            return ArmState(q=st.q, gripper=None, status={})
        return read
    monkeypatch.setattr(C, "follower_reader", no_grip_reader)
    w = MemWriter()
    holder = {}

    def keys(n):
        return {0: [" "], 30: ["\x1b"]}.get(n, [])
    f, st = _sw_factories(tmp_path, lambda q: q, writer=w, keys=ScriptKeys(fn=keys), holder=holder)
    collect_main(_sw_argv(tmp_path), f)
    assert w.frames == [] and w.episodes == []
    out = capsys.readouterr().out
    assert out.count("从臂夹爪读不到") == 1
    run = next((tmp_path / "runs").iterdir())
    evs = [json.loads(x) for x in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    kinds = [e["kind"] for e in evs]
    assert kinds.count("follower_gripper_missing") == 1
    # 跳过按原因计数 (空 episode 保存后计数器清零, 看变化沿事件)
    assert any(e["kind"] == "collect_skip" and e["data"].get("reason") == "follower_gripper_missing" for e in evs)


# ---------------------------------------------------------------- 慢速对齐 (2026-11-10 上机加, teleop.approach_*)
def _moving_cpv(arm):
    """FakeArm.move_cpv 只记录; 慢速对齐测试需要它真的把该关节目标挪过去。"""
    orig = arm.move_cpv

    def mv(joint, pos):
        orig(joint, pos)
        arm._step()
        arm._target = arm._target.copy()
        arm._target[joint - 1] = float(pos)
    arm.move_cpv = mv
    arm.speeds = []
    arm.set_speed_percent = arm.speeds.append


def test_collect_software_approaches_leader_then_runs(tmp_path, capsys):
    f, st = _sw_factories(tmp_path, lambda q: q + np.r_[0, 0, 10 * DEG, 0, 0, 0, 0], tau=0.05)
    orig = f.session

    def session(profile, clk):
        s = orig(profile, clk)
        _moving_cpv(st["arm"])
        return s
    f.session = session
    rc = collect_main(_sw_argv(tmp_path), f)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "慢速对齐完成" in out and "主从对齐 OK" in out
    arm = st["arm"]
    assert [c for c in arm.commands if c[0] == "move_cpv"]  # 先 move_cpv 慢速移过去
    assert arm.speeds[0] == 15 and arm.speeds[-1] == load_profile("collect_software").hardware.speed_percent
    first_mj = next(c for c in arm.commands if c[0] == "move_j")
    # 安全链基线已重设: 首拍目标 = 主臂 (≈ 已到位的从臂), 不往旧位姿拉
    np.testing.assert_allclose(first_mj[1], st["leader"].read().value.q if hasattr(st["leader"].read(), "value")
                               else st["leader"].read().q, atol=np.radians(2))
    run = next((tmp_path / "runs").iterdir())
    assert "teleop_approach" in (run / "events.jsonl").read_text(encoding="utf-8")


def test_collect_software_approach_refuses_large_gap(tmp_path, capsys):
    f, st = _sw_factories(tmp_path, lambda q: q + np.r_[0, 0, 60 * DEG, 0, 0, 0, 0])
    # collect_software 自 11-10 起 approach_max_deg=360 (czj: 不拒绝); 这里显式设回默认 45 测拒绝逻辑本身
    rc = collect_main(_sw_argv(tmp_path, "teleop.approach_max_deg=45"), f)
    out = capsys.readouterr().out
    assert rc == 3 and "approach_max_deg" in out
    assert [c for c in st["arm"].commands if c[0].startswith("move")] == []


def test_collect_software_approach_waits_for_slow_gripper(tmp_path, capsys):
    """上机 2026-11-10 (UI): 关节差小 (4.9°) 时关节先到位返回, 夹爪还在张 -> 对齐检查报夹爪差 11.7 mm 拒绝。现在等夹爪。"""
    f, st = _sw_factories(tmp_path, lambda q: q + np.r_[4.9 * DEG, 0, 0, 0, 0, 0, 0], leader_grip=0.09, tau=0.05)
    orig = f.session

    def session(profile, clk):
        s = orig(profile, clk)
        _moving_cpv(st["arm"])
        st["grip"].tau = 0.4  # 夹爪比关节慢得多
        return s
    f.session = session
    rc = collect_main(_sw_argv(tmp_path), f)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "慢速对齐完成" in out and "夹爪差" in out and "主从对齐 OK" in out


def test_dataset_format_detection_and_mixing_refused(tmp_path):
    """11-11: 默认改 B 格式后, A/B 目录不许混写 (CLI 与 UI 共用 build_writer 前的核对)。"""
    from realstack.apps.collect import check_dataset_format, dataset_format
    assert dataset_format(tmp_path / "nope") == "missing"
    e = tmp_path / "empty"; e.mkdir()
    assert dataset_format(e) == "empty"
    a = tmp_path / "a"; (a / "meta").mkdir(parents=True); (a / "meta" / "info.json").write_text("{}")
    assert dataset_format(a) == "lerobot"
    b = tmp_path / "b"; (b / "episode_0" / "arm").mkdir(parents=True)
    assert dataset_format(b) == "agilex_raw"
    check_dataset_format("agilex_raw8", b)
    check_dataset_format("agilex_raw8", e)
    check_dataset_format("lerobot16", a)
    with pytest.raises(ConfigError, match="不能混写"):
        check_dataset_format("agilex_raw8", a)
    with pytest.raises(ConfigError, match="不能混写"):
        check_dataset_format("lerobot16", b)


def test_agilex_writer_next_idx_tracks_index(tmp_path):
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    assert AgilexRawWriter(tmp_path, start_index=7).next_idx == 7
