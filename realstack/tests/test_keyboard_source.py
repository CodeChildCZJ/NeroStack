"""KeyboardInterventionSource 测试: 假 KeyReader 注入, 非 TTY 降级, 回放循环里 h→HOLD / g→恢复。

对标: LeRobot keyboard listener 的"每拍取走已按下的键"; 差异: 无 (只测协议行为)。
"""
import sys

import numpy as np

from realstack.config.loader import load_profile
from realstack.config.schema import InterventionCfg
from realstack.core.clock import FakeClock
from realstack.flywheel.keyboard import ConsoleKeyReader, KeyboardInterventionSource


class FakeReader:
    def __init__(self, script):
        self.script, self.n = script, 0

    def read_available(self):
        out = self.script[self.n] if self.n < len(self.script) else []
        self.n += 1
        return out


def _src(script):
    return KeyboardInterventionSource(InterventionCfg(preset="diagnostic").keymap, reader=FakeReader(script), clock=FakeClock(3.0))


def test_default_keymap_is_basic_only():
    """czj 2026-11-09: 默认只要 h 停 / g 恢复 (+ x 清故障, t/b DAgger 接管交还), 诊断键不在默认里。"""
    km = InterventionCfg().keymap
    assert {k: v[0] for k, v in km.items()} == {"h": "hold", "g": "resume", "x": "clear",
                                                "t": "takeover", "b": "handback", "a": "align",   # a: 11-19 主臂镜像对齐
                                                "z": "discard_last"}   # z: 11-22 DAgger 撤销最近一段接管


def test_explicit_keymap_wins_over_preset():
    assert InterventionCfg(preset="diagnostic", keymap={"h": ("hold", {})}).keymap == {"h": ("hold", {})}


def test_diag_profile_loads_with_diagnostic_keys():
    from realstack.config.loader import load_profile
    p = load_profile("bench_ref_diag")
    assert p.intervention.enabled and p.intervention.preset == "diagnostic"
    assert p.intervention.keymap["k"][0] == "bias" and "intervention_bias" in p.policy.shapers


def test_diagnostic_keymap_covers_legacy_client_b():
    km = InterventionCfg(preset="diagnostic").keymap
    assert km["c"][0] == "force_close" and km["o"][0] == "force_open"
    assert tuple(km["j"]) == ("bias", {"axis": "j7", "sign": -1})
    assert tuple(km["k"]) == ("bias", {"axis": "j7", "sign": 1})
    assert tuple(km["u"]) == ("bias", {"axis": "j4", "sign": -1})
    assert tuple(km["i"]) == ("bias", {"axis": "j4", "sign": 1})
    assert tuple(km["n"]) == ("bias", {"axis": "j2", "sign": -1})
    assert tuple(km["m"]) == ("bias", {"axis": "j2", "sign": 1})
    assert [km[k][0] for k in "rhgx"] == ["reset_bias", "hold", "resume", "clear"]
    assert InterventionCfg().enabled is False


def test_poll_maps_keys_to_events():
    evs = _src([["k", "h", "q"]]).poll()
    assert [e.action for e in evs] == ["bias", "hold", "unmapped"]
    assert evs[0].data == {"axis": "j7", "sign": 1} and evs[0].key == "k" and evs[0].t == 3.0
    assert evs[2].key == "q" and evs[2].data == {}


def test_poll_empty_and_per_tick_drain():
    s = _src([[], ["c"], []])
    assert s.poll() == []
    assert [e.action for e in s.poll()] == ["force_close"]
    assert s.poll() == []


def test_event_data_is_not_shared_with_keymap():
    s = _src([["k"]])
    ev = s.poll()[0]
    ev.data["sign"] = 99
    assert s.keymap["k"][1]["sign"] == 1


def test_non_tty_warns_once_and_polls_empty(monkeypatch, capsys):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    s = KeyboardInterventionSource(InterventionCfg().keymap, clock=FakeClock())
    assert s.poll() == [] and s.poll() == []
    out = capsys.readouterr()
    assert (out.out + out.err).count("警告") == 1
    s.close()
    ConsoleKeyReader().close()


def test_hold_and_resume_in_replay_loop(tmp_path):
    from realstack.apps.replay import build_replay_loop
    from realstack.hw.replay.legacy_npz import load_legacy_traj
    from realstack.policy.fake_client import FakePolicyClient
    state = np.zeros((30, 8), dtype=np.float32)
    state[:, 7] = 40.0
    fixture = tmp_path / "hold_resume.npz"
    np.savez(fixture, t=np.arange(30) / 30, state=state, raw=state, safe=state)
    tr = load_legacy_traj(fixture)
    prof = load_profile("bench_ref")
    chunk = np.zeros((prof.control.horizon, 8), np.float32)
    chunk[:, 7] = 40.0
    clock = FakeClock()
    script = [[]] * 4 + [["h"]] + [[]] * 3 + [["g"]] + [[]] * 20
    src = KeyboardInterventionSource(InterventionCfg(preset="diagnostic").keymap, reader=FakeReader(script), clock=clock)
    loop = build_replay_loop(tr, FakePolicyClient([chunk], clock=clock), prof, tmp_path, clock=clock, record=False,
                             intervention=src)
    assert loop.run(max_steps=15) == "ok"
    assert loop.worst_mode.name == "HOLD"


class _FakeTermios:
    TCIFLUSH, TCSADRAIN = 0, 1

    def __init__(self, fail_restore=False):
        self.calls, self.fail_restore = [], fail_restore

    def tcgetattr(self, fd):
        return ["orig"]

    def tcflush(self, fd, q):
        self.calls.append("flush")

    def tcsetattr(self, fd, when, attrs):
        if self.fail_restore:
            raise OSError("boom")
        self.calls.append(("restore", attrs))


def _linux_tty(monkeypatch, ft):
    import types
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "termios", ft)
    monkeypatch.setitem(sys.modules, "tty", types.SimpleNamespace(setcbreak=lambda fd: ft.calls.append("cbreak")))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys.stdin, "fileno", lambda: 0, raising=False)
    monkeypatch.setattr("select.select", lambda *a: ([], [], []), raising=False)
    monkeypatch.setattr("atexit.register", lambda f: None)


def test_reader_is_lazy_then_flushes_and_restores(monkeypatch):
    ft = _FakeTermios()
    _linux_tty(monkeypatch, ft)
    r = ConsoleKeyReader()
    assert ft.calls == []  # 构造不进 cbreak
    r.close()  # 从未启动 → 无需恢复
    assert ft.calls == []
    r = ConsoleKeyReader()
    assert r.read_available() == [] and ft.calls == ["cbreak"]
    r.close()
    r.close()
    assert ft.calls == ["cbreak", "flush", ("restore", ["orig"])]


def test_read_after_close_never_reenters_cbreak(monkeypatch):
    """final fix wave #7: close() 之后 read_available() 返回 [] 且不再进 cbreak (无论之前是否启动过)。"""
    ft = _FakeTermios()
    _linux_tty(monkeypatch, ft)
    r = ConsoleKeyReader()
    r.close()                       # 从未启动就关
    assert r.read_available() == [] and ft.calls == []
    r = ConsoleKeyReader()
    r.read_available()
    r.close()
    n = len(ft.calls)
    assert r.read_available() == [] and r.read_available() == []
    assert ft.calls[n:] == [] and ft.calls.count("cbreak") == 1


def test_restore_failure_warns_stty_sane(monkeypatch, capsys):
    ft = _FakeTermios(fail_restore=True)
    _linux_tty(monkeypatch, ft)
    r = ConsoleKeyReader()
    r.read_available()
    r.close()
    assert "stty sane" in capsys.readouterr().err


def test_exception_before_try_in_run_main_leaves_terminal_untouched(monkeypatch, tmp_path):
    import pytest

    import realstack.eval.record as rec_mod
    from realstack.apps.run import Factories, main as run_main
    from realstack.tests.test_cli import _run_factories

    ft = _FakeTermios()
    _linux_tty(monkeypatch, ft)

    def boom(*a, **k):
        raise RuntimeError("record boom")

    monkeypatch.setattr(rec_mod, "RunRecord", boom)
    from realstack.policy.fake_client import FakePolicyClient
    f, args = _run_factories(tmp_path, lambda p: FakePolicyClient([]))
    with pytest.raises(RuntimeError, match="record boom"):
        run_main(args + ["--intervention"], f)
    assert "cbreak" not in ft.calls  # 终端从未被改动
