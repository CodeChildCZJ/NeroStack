"""view-raw: 原始数据查看器的按键逻辑 / 标记存盘 / 清洗计划 (不开窗口)。"""
import json
from pathlib import Path

import numpy as np
import pytest

from realstack.apps import view_raw as vr


def _make_ep(root: Path, k: int, n: int = 30, t0: float = 1000.0) -> Path:
    ep = root / f"episode_{k}"
    for i in range(n):
        t = t0 + i / 30
        for cam in vr.CAMS:
            d = ep / "camera" / "color" / cam; d.mkdir(parents=True, exist_ok=True)
            (d / f"{t:.6f}.jpg").write_bytes(b"x")
        for arm in ("master", "puppet"):
            d = ep / "arm" / "jointState" / arm; d.mkdir(parents=True, exist_ok=True)
            pos = [0.0] * 7 + [float(i)]
            (d / f"{t + 0.001:.6f}.json").write_text(json.dumps({"position": pos}), encoding="utf-8")
    return ep


@pytest.fixture
def batch(tmp_path):
    b = tmp_path / "raw" / "socket" / "v1"
    for k in (0, 1, 10, 2):
        _make_ep(b, k)
    (b / "realstack_episodes.jsonl").write_text("{}\n", encoding="utf-8")
    return b


def test_list_and_load_sorted_numerically(batch):
    names = [p.name for p in vr.list_episodes(batch)]
    assert names == ["episode_0", "episode_1", "episode_2", "episode_10"]
    ep = vr.load_episode(batch / "episode_1", with_z=False)
    assert len(ep) == 30 and ep.puppet.shape == (30, 8) and ep.master[5, 7] == 5.0
    assert ep.frame_path("cam_wrist", 3).name == f"{1000 + 3 / 30:.6f}.jpg"
    assert ep.puppet[ep.arm_index(29), 7] == 29.0


def test_keys_navigate_and_mark(batch):
    v = vr.Viewer(batch, loader=lambda p: vr.load_episode(p, with_z=False))
    assert v.handle_key(ord("d")) and v.i == 1
    v.handle_key(vr.K_RIGHT); v.handle_key(vr.K_LEFT); assert v.i == 1
    v.handle_key(ord(".")); assert v.i == 29   # 跳 1 s 超过末尾 (30 帧 < 1 s) -> 停在最后一帧
    v.handle_key(ord("s")); assert v.ep.name == "episode_1" and v.i == 0
    v.handle_key(ord("x"))
    rp = vr.review_path(batch)
    assert rp.parent == batch.parent and json.loads(rp.read_text(encoding="utf-8"))["episode_1"]["bad"] is True
    v.handle_key(ord("x")); assert "episode_1" not in json.loads(rp.read_text(encoding="utf-8"))
    v.handle_key(vr.K_DOWN); v.handle_key(vr.K_DOWN); v.handle_key(vr.K_DOWN)
    assert v.ep.name == "episode_10"  # 末尾不越界
    v.handle_key(ord("w")); assert v.ep.name == "episode_2"
    v.handle_key(ord("4")); assert v.speed == 8
    assert v.handle_key(ord("q")) is False and v.handle_key(27) is False


def test_trim_order_enforced_and_playback(batch):
    v = vr.Viewer(batch, loader=lambda p: vr.load_episode(p, with_z=False))
    v.i = 20; v.handle_key(ord("["))
    v.i = 5; v.handle_key(ord("]"))
    assert "rejected" in v.msg and v.review.get("episode_0")["trim"][1] is None
    v.i = 25; v.handle_key(ord("]"))
    assert v.review.get("episode_0")["trim"] == [pytest.approx(1000 + 20 / 30), pytest.approx(1000 + 25 / 30)]
    v.handle_key(ord("c")); assert v.review.get("episode_0")["trim"] == [None, None]
    v.i = 0; v.handle_key(ord(" ")); v.tick(0.5)
    assert 14 <= v.i <= 16 and v.playing
    v.tick(5.0); assert v.i == 29 and not v.playing


def test_apply_plan_moves_bad_and_trimmed_frames_outside_batch(batch):
    r = vr.Review(vr.review_path(batch))
    r.toggle_bad("episode_2")
    r.set_trim("episode_1", 0, 1000 + 10 / 30 - 1e-4)   # 留下帧 10..19
    r.set_trim("episode_1", 1, 1000 + 19 / 30 + 0.002)
    plan = vr.plan_apply(batch, r)
    rej = batch.parent / "v1__rejected"
    assert all(dst.is_relative_to(rej) for _, _, dst in plan)
    assert vr.apply_plan(plan) == len(plan)
    assert not (batch / "episode_2").exists() and (rej / "episode_2").is_dir()
    left = sorted((batch / "episode_1" / "camera" / "color" / "cam_high").glob("*.jpg"))
    assert len(left) == 10 and len(sorted((batch / "episode_1" / "arm" / "jointState" / "puppet").glob("*.json"))) == 10
    assert (batch / "episode_0").is_dir() and (batch / "realstack_episodes.jsonl").is_file()
    assert vr.plan_apply(batch, r) == []  # 幂等: 再算一次没有要挪的 (坏条已挪走, 裁剪外的帧已挪走)


def test_main_apply_dry_run_does_not_move(batch, capsys):
    vr.Review(vr.review_path(batch)).toggle_bad("episode_0")
    assert vr.view_raw_main([str(batch), "--apply"]) == 0
    assert (batch / "episode_0").is_dir() and "加 --yes" in capsys.readouterr().out
    assert vr.view_raw_main([str(batch), "--apply", "--yes"]) == 0
    assert not (batch / "episode_0").exists()


def test_cli_dispatch_registered():
    from realstack.apps import cli
    assert "view-raw" in cli.USAGE
