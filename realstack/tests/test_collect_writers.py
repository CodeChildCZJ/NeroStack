"""采集写盘器 parity: 新 LeRobotWriter / AgilexRawWriter vs 冻结旧写盘器 (legacy_ref)。

对标: legacy_ref/lerobot_recorder.py::LeRobotRecorder (+ record_tick.py 单拍组帧),
      legacy_ref/raw_episode_writer.py::RawEpisodeWriter / norm_grip (+ record_b_raw 主循环组 master/puppet)。
差异: 旧写盘器喂 deg/mm (按 realstack.core.units 由同一组 SI 值换算, 即写盘器边界换算的定义);
      新写盘器喂 SI CollectFrame。mp4 不比字节, 比编解码参数 + 帧数 + 解码后像素。
      旧 lerobot_recorder 一 import 就全局 monkey-patch lerobot encode_video_frames;
      本模块用 fixture 只在"调用旧 recorder"期间装上该 patch, 其余时间恢复原函数。
"""
from __future__ import annotations

import contextlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from realstack.collect.base import CollectFrame, EmptyEpisodeError, FrameRejected, writer_registry
from realstack.core.errors import ContractError
from realstack.core.types import ArmState
from realstack.core.units import m2mm, rad2deg

REPO = Path(__file__).resolve().parents[2]
T = "pick up the pink sponge and put it in the blue bucket"
H, W = 48, 64


# ----------------------------------------------------------------------------- synthetic input
# 夹爪边界 (m): 恰在开/合限位 (70 / 2 mm) 与旧 CAN 短帧值 −1 mm
EDGE_GRIPS = {5: (-0.001, 0.070), 6: (0.002, -0.001), 7: (0.070, 0.002)}


def synthetic_frames(n=45, seed=0, h=H, w=W, follower_grip_none_at=(), t0=1000.0, grip_overrides=None):
    """随机关节 (rad) / 夹爪 (m) + 渐变 + 噪声图像 (RGB)。grip_overrides: {i: (follower_m, leader_m)}。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    frames = []
    for i in range(n):
        fq = rng.uniform(-np.pi, np.pi, 7)
        lq = fq + rng.normal(0, 0.02, 7)
        fg = None if i in follower_grip_none_at else float(rng.uniform(0.0, 0.08))
        lg = float(rng.uniform(0.0, 0.08))
        if grip_overrides and i in grip_overrides:
            fg, lg = grip_overrides[i]
        base = (xx * 3 + yy * 2 + i * 5) % 256
        high = np.stack([base, (base + 80) % 256, (255 - base)], -1).astype(np.uint8)
        wrist = np.clip(high.astype(int) + rng.integers(-20, 20, high.shape), 0, 255).astype(np.uint8)
        frames.append(CollectFrame(
            t=t0 + i / 30.0,
            follower=ArmState(q=fq, gripper=fg, status={}),
            leader=ArmState(q=lq, gripper=lg, status={}),
            high_rgb=high, wrist_rgb=wrist))
    return frames


def _legacy_snaps(f: CollectFrame):
    """CollectFrame → 旧 CAN 快照 (deg/mm), 换算 = realstack.core.units (写盘器边界)。"""
    from realstack.tests.legacy_ref.can_streamer import FollowerSnapshot, LeaderSnapshot
    leader = LeaderSnapshot(joints_deg=[float(x) for x in rad2deg(f.leader.q)],
                            gripper_mm=float(m2mm(f.leader.gripper)))
    follower = FollowerSnapshot(joints_deg=[float(x) for x in rad2deg(f.follower.q)])
    fg_mm = None if f.follower.gripper is None else float(m2mm(f.follower.gripper))
    return leader, follower, fg_mm


# ----------------------------------------------------------------------------- legacy lerobot fixture
def _unwrap_legacy_patch(fn):
    """若 fn 是旧 lerobot_recorder 的 _patched 包装, 取出其闭包里的原函数。"""
    code = getattr(fn, "__code__", None)
    if code is not None and fn.__name__ == "_patched" and "_orig" in code.co_freevars:
        return fn.__closure__[code.co_freevars.index("_orig")].cell_contents
    return fn


@pytest.fixture(scope="module")
def legacy_lerobot():
    """导入旧 LeRobotRecorder, 但把全局 encode_video_frames 恢复成 lerobot 原函数;
    返回 (module, patch_ctx): 只在 `with patch_ctx():` 内装上旧 h264/crf23 patch (= 旧采集运行时状态)。"""
    pytest.importorskip("lerobot")
    pytest.importorskip("av")
    from lerobot.common.datasets import lerobot_dataset as ld
    from lerobot.common.datasets import video_utils as vu
    orig_vu = _unwrap_legacy_patch(vu.encode_video_frames)
    orig_ld = _unwrap_legacy_patch(ld.encode_video_frames)
    mod = importlib.import_module("realstack.tests.legacy_ref.lerobot_recorder")
    patched = ld.encode_video_frames
    if patched.__name__ != "_patched":          # 已被其它测试导入且被恢复过 → 重新装一次拿 patched
        mod._patch_codec_to_libx264(crf=23)
        patched = ld.encode_video_frames
    vu.encode_video_frames, ld.encode_video_frames = orig_vu, orig_ld

    @contextlib.contextmanager
    def patch_ctx():
        vu.encode_video_frames = ld.encode_video_frames = patched
        try:
            yield
        finally:
            vu.encode_video_frames, ld.encode_video_frames = orig_vu, orig_ld

    yield mod, patch_ctx
    vu.encode_video_frames, ld.encode_video_frames = orig_vu, orig_ld


def _write_legacy_lerobot(legacy, root: Path, frames, episodes=1):
    mod, patch_ctx = legacy
    from realstack.tests.legacy_ref.record_tick import legacy_record_tick
    with patch_ctx():
        rec = mod.LeRobotRecorder(str(root), task=T, fps=30, cam_h=H, cam_w=W)
        for _ in range(episodes):
            buf = mod.EpisodeBuffer()
            for i, f in enumerate(frames):
                leader, follower, fg_mm = _legacy_snaps(f)
                cw = SimpleNamespace(rgb=np.ascontiguousarray(f.wrist_rgb[..., ::-1]), frame_idx=i, capture_ts=f.t)
                ch = SimpleNamespace(rgb=np.ascontiguousarray(f.high_rgb[..., ::-1]), frame_idx=i, capture_ts=f.t)
                reason, qpos, action, rgb_w, rgb_h = legacy_record_tick(
                    cw, ch, leader, follower, fg_mm, i - 1, i - 1, f.t)
                assert reason is None
                rec.add_frame(qpos, action, rgb_w, rgb_h)
                buf.note_frame(f.t, {})
            rec.save(buf)
        stats = rec.finalize_stats()
        rec.ds.stop_image_writer()
    return stats


def _write_new_lerobot(root: Path, frames, episodes=1):
    from realstack.collect.writers.lerobot import LeRobotWriter
    w = LeRobotWriter(root, task=T, fps=30, cam_h=H, cam_w=W)
    paths = []
    for _ in range(episodes):
        w.begin({"operator": "test"})
        for f in frames:
            w.add(f)
        paths.append(w.end("success"))
    stats = w.finalize()
    w.close()
    return paths, stats


def _parquet(root: Path):
    import pandas as pd
    files = sorted((root / "data").rglob("*.parquet"))
    return [(p.relative_to(root).as_posix(), pd.read_parquet(p)) for p in files]


def _video_info(path: Path):
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        params = dict(codec=s.codec_context.name, pix_fmt=s.codec_context.pix_fmt,
                      w=s.codec_context.width, h=s.codec_context.height, rate=str(s.average_rate))
        frames = [fr.to_ndarray(format="rgb24") for fr in c.decode(s)]
    return params, frames


COLS = ("observation.state", "action", "frame_index", "episode_index", "task_index", "index", "timestamp")


def _assert_same_dataset(old: Path, new: Path):
    po, pn = _parquet(old), _parquet(new)
    assert [p for p, _ in po] == [p for p, _ in pn]
    for (_, a), (_, b) in zip(po, pn):
        assert list(a.columns) == list(b.columns)
        for col in COLS:
            np.testing.assert_array_equal(np.stack(a[col].to_numpy()), np.stack(b[col].to_numpy()), err_msg=col)
    io = json.loads((old / "meta/info.json").read_text())
    inn = json.loads((new / "meta/info.json").read_text())
    assert io == inn                                         # features (含 video codec info) / fps / 计数 / 路径模板
    for name in ("tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
        assert (old / "meta" / name).read_text() == (new / "meta" / name).read_text(), name
    vo = sorted(p.relative_to(old).as_posix() for p in old.rglob("*.mp4"))
    vn = sorted(p.relative_to(new).as_posix() for p in new.rglob("*.mp4"))
    assert vo == vn and vo
    for rel in vo:
        (ip, fo), (jp, fn) = _video_info(old / rel), _video_info(new / rel)
        assert ip == jp and ip["codec"] == "h264" and ip["pix_fmt"] == "yuv420p"
        assert len(fo) == len(fn)
        for x, y in zip(fo, fn):
            assert np.abs(x.astype(int) - y.astype(int)).max() <= 2


# ----------------------------------------------------------------------------- lerobot16
def test_registry_names():
    import realstack.collect.writers  # noqa: F401
    assert {"lerobot16", "agilex_raw8"} <= set(writer_registry._items)


def test_lerobot_writer_matches_legacy_recorder(tmp_path, legacy_lerobot):
    frames = synthetic_frames(n=45, seed=0, follower_grip_none_at=(3, 17), grip_overrides=EDGE_GRIPS)
    so = _write_legacy_lerobot(legacy_lerobot, tmp_path / "old", frames)
    paths, sn = _write_new_lerobot(tmp_path / "new", frames)
    assert paths[0] == tmp_path / "new" / "data/chunk-000/episode_000000.parquet"
    assert so["episodes"] == sn["episodes"] == 1 and so["wrote"] and sn["wrote"]
    _assert_same_dataset(tmp_path / "old", tmp_path / "new")
    assert (tmp_path / "old/meta/stats.json").read_text() == (tmp_path / "new/meta/stats.json").read_text()
    info = json.loads((tmp_path / "new/meta/info.json").read_text())
    assert info["features"]["observation.state"]["names"][:8] == [
        "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_j6", "right_j7", "right_gripper"]
    assert info["fps"] == 30


def test_lerobot_state_gripper_is_follower(tmp_path):
    pytest.importorskip("lerobot")
    frames = synthetic_frames(n=6, seed=1, follower_grip_none_at=(2,))
    _write_new_lerobot(tmp_path / "ds", frames)
    df = _parquet(tmp_path / "ds")[0][1]
    st, ac = np.stack(df["observation.state"].to_numpy()), np.stack(df["action"].to_numpy())
    for i, f in enumerate(frames):
        fg = f.follower.gripper if f.follower.gripper is not None else f.leader.gripper
        assert st[i, 7] == np.float32(f.follower.gripper * 1000.0 if i != 2 else f.leader.gripper * 1000.0)
        assert st[i, 7] == np.float32(fg * 1000.0)
        assert ac[i, 7] == np.float32(f.leader.gripper * 1000.0)
        np.testing.assert_array_equal(st[i, :7], np.degrees(f.follower.q).astype(np.float32))
        np.testing.assert_array_equal(ac[i, :7], np.degrees(f.leader.q).astype(np.float32))
        assert not st[i, 8:].any() and not ac[i, 8:].any()
    assert st[0, 7] != ac[0, 7]                       # copycat 回归: state 夹爪不是主臂


def test_resume_existing_lerobot_dataset(tmp_path, legacy_lerobot):
    from realstack.collect.writers.lerobot import LeRobotWriter
    fa, fb = synthetic_frames(n=8, seed=2), synthetic_frames(n=10, seed=3)
    _write_new_lerobot(tmp_path / "new", fa)
    w = LeRobotWriter(tmp_path / "new", task=T, fps=30, cam_h=H, cam_w=W)      # 重开同目录
    assert w.next_idx == 1
    w.begin({})
    for f in fb:
        w.add(f)
    p = w.end("failure")
    assert p.name == "episode_000001.parquet"
    w.finalize()
    w.close()
    # 旧 recorder 同样两段式续写 → 结果一致
    mod, patch_ctx = legacy_lerobot
    _write_legacy_lerobot(legacy_lerobot, tmp_path / "old", fa)
    _write_legacy_lerobot(legacy_lerobot, tmp_path / "old", fb)
    _assert_same_dataset(tmp_path / "old", tmp_path / "new")
    df = _parquet(tmp_path / "new")
    assert [int(d["episode_index"].iloc[0]) for _, d in df] == [0, 1]
    assert int(df[1][1]["index"].iloc[0]) == 8
    side = [json.loads(x) for x in (tmp_path / "new/meta/realstack_episodes.jsonl").read_text().splitlines()]
    assert [(s["episode_index"], s["outcome"], s["num_frames"]) for s in side] == [(0, "success", 8), (1, "failure", 10)]


def test_lerobot_discard_then_save(tmp_path):
    pytest.importorskip("lerobot")
    from realstack.collect.writers.lerobot import LeRobotWriter
    w = LeRobotWriter(tmp_path / "ds", task=T, fps=30, cam_h=H, cam_w=W)
    w.begin({})
    for f in synthetic_frames(n=4, seed=4):
        w.add(f)
    w.discard()
    with pytest.raises(EmptyEpisodeError):
        w.end("success")                                # 空 episode 报错 (自动 discard, 可立刻 begin)
    w.begin({})
    for f in synthetic_frames(n=5, seed=5):
        w.add(f)
    assert w.end("success").name == "episode_000000.parquet"
    w.close()
    assert len(_parquet(tmp_path / "ds")[0][1]) == 5


def _make_writer(kind, root):
    if kind == "lerobot16":
        pytest.importorskip("lerobot")
        from realstack.collect.writers.lerobot import LeRobotWriter
        return LeRobotWriter(root, task=T, fps=30, cam_h=H, cam_w=W)
    pytest.importorskip("cv2")
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    return AgilexRawWriter(root)


def _saved_frames(kind, w, path):
    if kind == "lerobot16":
        import pandas as pd
        return len(pd.read_parquet(path))
    return len(list((path / "arm/jointState/master").iterdir()))


@pytest.mark.parametrize("kind", ["lerobot16", "agilex_raw8"])
def test_leader_gripper_none_rejected_same_policy(tmp_path, kind):
    """两写盘器同一策略: FrameRejected(leader_gripper_missing), 该帧什么都不写, episode 保持打开。"""
    w = _make_writer(kind, tmp_path / "ds")
    fr = synthetic_frames(n=3, seed=6)
    bad = CollectFrame(t=fr[1].t, follower=fr[1].follower,
                       leader=ArmState(q=fr[1].leader.q, gripper=None, status={}),
                       high_rgb=fr[1].high_rgb, wrist_rgb=fr[1].wrist_rgb)
    w.begin({})
    w.add(fr[0])
    with pytest.raises(FrameRejected) as ei:
        w.add(bad)
    assert isinstance(ei.value, ContractError) and ei.value.reason == "leader_gripper_missing"
    w.add(fr[2])                                       # episode 仍打开
    p = w.end("success")
    assert _saved_frames(kind, w, p) == 2
    if kind == "agilex_raw8":
        assert len(_tree(p)) == 8 and not any(f"{bad.t:.6f}" in x for x in _tree(p))
    else:
        w.close()


@pytest.mark.parametrize("kind", ["lerobot16", "agilex_raw8"])
def test_empty_episode_same_error_and_reusable(tmp_path, kind):
    """空 episode: 同一 EmptyEpisodeError; 抛出前已自动 discard, 立刻 begin() 可复用同一 index。"""
    w = _make_writer(kind, tmp_path / "ds")
    w.begin({"try": 1})
    with pytest.raises(EmptyEpisodeError) as ei:
        w.end("success")
    assert isinstance(ei.value, ContractError)
    if kind == "agilex_raw8":
        assert not (tmp_path / "ds/episode_0").exists()
    w.begin({"try": 2})
    for f in synthetic_frames(n=3, seed=11):
        w.add(f)
    p = w.end("success")
    assert p.name in ("episode_000000.parquet", "episode_0")
    assert _saved_frames(kind, w, p) == 3
    if kind == "lerobot16":
        w.close()
        side = (tmp_path / "ds/meta/realstack_episodes.jsonl").read_text().splitlines()
    else:
        side = (tmp_path / "ds/realstack_episodes.jsonl").read_text().splitlines()
    assert [json.loads(x)["meta"] for x in side] == [{"try": 2}]


def test_lerobot_failed_save_does_not_reuse_stale_video(tmp_path, monkeypatch):
    """save 时 wrist 已编码、high 编码失败 → 下一条 episode (同 index) 不得复用陈旧 wrist mp4 / 残留 png。"""
    pytest.importorskip("lerobot")
    from lerobot.common.datasets import video_utils as vu
    from realstack.collect.writers.lerobot import LeRobotWriter
    real = vu.encode_video_frames
    calls = []

    def flaky(*a, **kw):
        calls.append(str(kw["video_path"]))
        if "cam_high" in str(kw["video_path"]) and len(calls) <= 2:
            raise RuntimeError("injected encode failure")
        return real(*a, **kw)

    monkeypatch.setattr(vu, "encode_video_frames", flaky)
    root = tmp_path / "ds"
    w = LeRobotWriter(root, task=T, fps=30, cam_h=H, cam_w=W)
    w.begin({})
    import dataclasses
    old = [dataclasses.replace(f, high_rgb=255 - f.high_rgb, wrist_rgb=255 - f.wrist_rgb)
           for f in synthetic_frames(n=9, seed=12)]          # 反色: 与下一条图像明显不同
    for f in old:
        w.add(f)
    with pytest.raises(RuntimeError):
        w.end("success")
    assert "cam_wrist" in calls[0]                      # wrist 确实先编码成功过
    assert not list(root.rglob("*.mp4"))                # 半成品 mp4 已删
    assert list(root.rglob("episode_000000/*.png"))     # T4 fix: png 保留 (可重试 end)
    assert (root / "crash.log").exists()
    w.discard()                                         # 操作员放弃这条 → 残渣清掉, 同 index 录新的
    assert not list(root.rglob("episode_000000/*.png"))
    new = synthetic_frames(n=6, seed=13)
    w.begin({})
    for f in new:
        w.add(f)
    assert w.end("success").name == "episode_000000.parquet"
    w.close()
    for cam, attr in (("cam_wrist", "wrist_rgb"), ("cam_high", "high_rgb")):
        _, dec = _video_info(root / f"videos/chunk-000/observation.images.{cam}/episode_000000.mp4")
        assert len(dec) == 6, cam
        def err(fs):
            return np.mean([np.abs(d.astype(int) - getattr(f, attr).astype(int)).mean() for d, f in zip(dec, fs)])
        assert err(new) < err(old) / 3, (cam, err(new), err(old))
    assert len(_parquet(root)[0][1]) == 6


def test_lerobot_discard_and_resume_purge_uncommitted(tmp_path):
    pytest.importorskip("lerobot")
    from realstack.collect.writers.lerobot import LeRobotWriter
    root = tmp_path / "ds"
    w = LeRobotWriter(root, task=T, fps=30, cam_h=H, cam_w=W)
    w.begin({})
    for f in synthetic_frames(n=3, seed=14):
        w.add(f)
    w.end("success")
    keep = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.mp4"))
    stale = [root / f"videos/chunk-000/observation.images.{c}/episode_000001.mp4" for c in ("cam_wrist", "cam_high")]

    def plant():
        for s_ in stale:
            s_.parent.mkdir(parents=True, exist_ok=True)
            s_.write_bytes(b"stale")
        d = root / "images/observation.images.cam_wrist/episode_000001"
        d.mkdir(parents=True, exist_ok=True)
        (d / "frame_000099.png").write_bytes(b"stale")

    w.begin({})
    for f in synthetic_frames(n=2, seed=15):
        w.add(f)
    plant()
    w.discard()
    assert not any(s_.exists() for s_ in stale)
    assert not (root / "images/observation.images.cam_wrist/episode_000001").exists()
    w.close()
    plant()
    w2 = LeRobotWriter(root, task=T, fps=30, cam_h=H, cam_w=W)       # resume 路径
    assert not any(s_.exists() for s_ in stale)
    assert not (root / "images/observation.images.cam_wrist/episode_000001").exists()
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*.mp4")) == keep   # 已提交的不动
    w2.close()


def test_hw_unit_chain_matches_legacy_within_atol():
    """P3-R1: 真机链路 CAN int mdeg → (T2 风格) rad → 写盘器 deg, 与旧 `mdeg*0.001` 在 atol=1e-9 内一致;
    夹爪 int µm (0x159 raw) → mm/1000 → m → 写盘器 mm 同理。byte parity 只针对合成输入。"""
    pytest.importorskip("cv2")
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    from realstack.collect.writers.lerobot import LeRobotWriter
    from realstack.core.units import DEG2RAD, MM2M
    rng = np.random.default_rng(16)
    w = AgilexRawWriter(Path(__import__("tempfile").mkdtemp()))
    w.begin({})
    worst = 0.0
    for i in range(200):
        f_mdeg = rng.integers(-180000, 180001, 7)
        l_mdeg = rng.integers(-180000, 180001, 7)
        f_raw, l_raw = (int(x) for x in rng.integers(0, 100001, 2))
        legacy_f, legacy_l = f_mdeg * 0.001, l_mdeg * 0.001             # 旧 can_streamer: mdeg * 0.001 → deg
        fr = CollectFrame(
            t=1.0 + i, high_rgb=None, wrist_rgb=None,
            follower=ArmState(q=(f_mdeg * 0.001) * DEG2RAD, gripper=(f_raw / 1000.0) * MM2M, status={}),
            leader=ArmState(q=(l_mdeg * 0.001) * DEG2RAD, gripper=(l_raw / 1000.0) * MM2M, status={}))
        st, ac = LeRobotWriter.to_16(fr)
        np.testing.assert_allclose(st[:7], legacy_f.astype(np.float32), rtol=0, atol=np.spacing(np.float32(180)))
        np.testing.assert_allclose(ac[:7], legacy_l.astype(np.float32), rtol=0, atol=np.spacing(np.float32(180)))
        w.add(fr)
        d = w._ep.dir / "arm/jointState"
        mpos = json.loads((d / f"master/{fr.t:.6f}.json").read_text())["position"]
        ppos = json.loads((d / f"puppet/{fr.t:.6f}.json").read_text())["position"]
        for got, want in ((mpos[:7], legacy_l), (ppos[:7], legacy_f),
                          ([mpos[7]], [l_raw / 1000.0]), ([ppos[7]], [f_raw / 1000.0])):
            err = float(np.max(np.abs(np.asarray(got) - np.asarray(want))))
            worst = max(worst, err)
            assert err <= 1e-9, (got, want)
    assert worst <= 1e-9


_CODEC_PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import realstack.tests.test_collect_writers as t
from lerobot.common.datasets import video_utils as vu
assert vu.encode_video_frames.__name__ != "_patched"
t._write_new_lerobot(Path(sys.argv[2]), t.synthetic_frames(n=12, seed=7))
assert "realstack.tests.legacy_ref.lerobot_recorder" not in sys.modules
"""


def test_lerobot_codec_independent_of_legacy_patch(tmp_path, legacy_lerobot):
    """新写盘器显式传 vcodec/crf/g: 旧 patch 装着 / 没装 / 全新进程 (从未 import 旧模块) 三种结果一致。"""
    _, patch_ctx = legacy_lerobot
    frames = synthetic_frames(n=12, seed=7)
    _write_new_lerobot(tmp_path / "plain", frames)
    with patch_ctx():
        _write_new_lerobot(tmp_path / "patched", frames)
    r = subprocess.run([sys.executable, "-c", _CODEC_PROBE, str(REPO), str(tmp_path / "fresh")],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-3000:]
    _assert_same_dataset(tmp_path / "plain", tmp_path / "patched")
    _assert_same_dataset(tmp_path / "plain", tmp_path / "fresh")
    info = json.loads((tmp_path / "fresh/meta/info.json").read_text())
    assert info["features"]["observation.images.cam_high"]["info"]["video.codec"] == "h264"


def test_lerobot_codec_constants():
    from realstack.collect.writers.lerobot import LeRobotWriter
    assert (LeRobotWriter.VCODEC, LeRobotWriter.CRF, LeRobotWriter.G, LeRobotWriter.PIX_FMT) == \
        ("h264", 23, None, "yuv420p")


def test_product_modules_do_not_import_lerobot_or_legacy():
    code = ("import sys; import realstack.collect.writers, realstack.collect.writers.lerobot, "
            "realstack.collect.writers.agilex_raw; "
            "bad=[m for m in sys.modules if m.startswith(('lerobot','realstack.tests','cv2'))]; "
            "assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]


# ----------------------------------------------------------------------------- agilex_raw8
def _tree(root: Path):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _write_legacy_raw(ep_dir: Path, frames, open_mm=None, closed_mm=None, stamps_fn=None):
    """= record_b_raw 主循环 recording 分支 (组 master/puppet + write_cam), 喂 deg/mm + BGR。"""
    from realstack.tests.legacy_ref.raw_episode_writer import RawEpisodeWriter, norm_grip
    w = RawEpisodeWriter(ep_dir)
    for f in frames:
        leader, follower, fg_mm = _legacy_snaps(f)
        st = stamps_fn(f) if stamps_fn else {k: f.t for k in ("master", "puppet", "cam_high", "cam_wrist")}
        lg = norm_grip(leader.gripper_mm, open_mm, closed_mm)
        master_pos = list(leader.joints_deg[:7]) + [lg if lg is not None else 0.0]
        w.write_arm("master", st["master"], master_pos)
        fg = fg_mm if fg_mm is not None else leader.gripper_mm
        fgn = norm_grip(fg, open_mm, closed_mm)
        puppet_pos = list(follower.joints_deg[:7]) + [fgn if fgn is not None else 0.0]
        w.write_arm("puppet", st["puppet"], puppet_pos)
        w.write_cam("cam_high", st["cam_high"], np.ascontiguousarray(f.high_rgb[..., ::-1]))
        w.write_cam("cam_wrist", st["cam_wrist"], np.ascontiguousarray(f.wrist_rgb[..., ::-1]))
    return w


def _assert_same_tree(a: Path, b: Path):
    ta, tb = _tree(a), _tree(b)
    assert ta == tb and ta
    for rel in ta:
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel


@pytest.mark.parametrize("grip", [(None, None), (70.0, 2.0)])
def test_agilex_raw_matches_legacy_bytes(tmp_path, grip):
    pytest.importorskip("cv2")
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    frames = synthetic_frames(n=20, seed=8, follower_grip_none_at=(4, 9), grip_overrides=EDGE_GRIPS)
    _write_legacy_raw(tmp_path / "old/episode_0", frames, *grip)
    w = AgilexRawWriter(tmp_path / "new", start_index=0, grip_open_mm=grip[0], grip_closed_mm=grip[1])
    w.begin({"operator": "test"})
    for f in frames:
        w.add(f)
    p = w.end("success")
    assert p == tmp_path / "new/episode_0"
    _assert_same_tree(tmp_path / "old/episode_0", tmp_path / "new/episode_0")
    assert len(_tree(p)) == 4 * 20
    rec = json.loads(next((p / "arm/jointState/puppet").iterdir()).read_text())
    assert len(rec["position"]) == 8 and rec["velocity"] == [0.0] * 8
    # 边界值: 归一时 −1 mm → 0, 恰在限位 → ~1 / 0; raw 时 −1 mm 原样
    m = lambda i, s: json.loads((p / f"arm/jointState/{s}/{frames[i].t:.6f}.json").read_text())["position"][7]
    if grip[0] is None:
        assert m(6, "master") == pytest.approx(-1.0, abs=1e-9) and m(5, "puppet") == pytest.approx(-1.0, abs=1e-9)
    else:
        assert m(6, "master") == 0.0 and m(5, "puppet") == 0.0
        assert m(5, "master") == pytest.approx(1.0, abs=1e-9) and m(7, "master") == pytest.approx(0.0, abs=1e-9)
        assert m(7, "puppet") == pytest.approx(1.0, abs=1e-9) and m(6, "puppet") == pytest.approx(0.0, abs=1e-9)


def test_agilex_raw_dedup_and_skip_nonpositive_ts(tmp_path):
    pytest.importorskip("cv2")
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    base = synthetic_frames(n=8, seed=9, t0=0.0)
    # 各路独立时间戳 (= 旧 record_b_raw: leader/follower/cam 各自 ts); 含 ≤0 与重复
    plan = [
        {"master": -1.0, "puppet": 0.0, "cam_high": 0.0, "cam_wrist": -0.5},
        {"master": 0.5, "puppet": 0.5, "cam_high": 0.5, "cam_wrist": 0.5},
        {"master": 0.5, "puppet": 0.6, "cam_high": 0.5, "cam_wrist": 0.7},
        {"master": 0.8, "puppet": 0.6, "cam_high": 0.5, "cam_wrist": 0.7},
        {"master": 0.9, "puppet": 0.9, "cam_high": 0.9, "cam_wrist": 0.9},
        {"master": 0.9, "puppet": 0.9, "cam_high": 0.9, "cam_wrist": 0.9},
        {"master": 1.0, "puppet": 1.1, "cam_high": 1.2, "cam_wrist": 1.3},
        {"master": 1.4, "puppet": 1.4, "cam_high": 1.4, "cam_wrist": 1.4},
    ]
    frames = [CollectFrame(t=f.t if f.t > 0 else 0.0, follower=f.follower, leader=f.leader,
                           high_rgb=f.high_rgb, wrist_rgb=f.wrist_rgb, stamps=s) for f, s in zip(base, plan)]
    lw = _write_legacy_raw(tmp_path / "old/episode_3", frames, stamps_fn=lambda f: f.stamps)
    w = AgilexRawWriter(tmp_path / "new", start_index=3)
    w.begin({})
    for f in frames:
        w.add(f)
    assert w.counts == lw.counts == {"master": 5, "puppet": 5, "cam_high": 4, "cam_wrist": 5}
    p = w.end("success")
    _assert_same_tree(tmp_path / "old/episode_3", p)
    names = sorted(x.name for x in (p / "arm/jointState/master").iterdir())
    assert names == ["0.500000.json", "0.800000.json", "0.900000.json", "1.000000.json", "1.400000.json"]
    # 默认 (无 stamps) 各路都用 frame.t; t<=0 整帧不写
    w.begin({})
    w.add(CollectFrame(t=0.0, follower=base[0].follower, leader=base[0].leader,
                       high_rgb=base[0].high_rgb, wrist_rgb=base[0].wrist_rgb))
    assert sum(w.counts.values()) == 0
    w.add(base[1])
    w.add(base[1])
    assert w.counts == {"master": 1, "puppet": 1, "cam_high": 1, "cam_wrist": 1}
    assert w.end("success") == tmp_path / "new/episode_4"
    summary = w.finalize()
    assert summary["episodes"] == 2
    side = [json.loads(x) for x in (tmp_path / "new/realstack_episodes.jsonl").read_text().splitlines()]
    assert [s["episode_index"] for s in side] == [3, 4]


def test_agilex_raw_discard_empty_and_collision(tmp_path):
    pytest.importorskip("cv2")
    from realstack.collect.writers.agilex_raw import AgilexRawWriter, next_free_index
    f = synthetic_frames(n=2, seed=10)
    w = AgilexRawWriter(tmp_path / "out")
    w.begin({})
    w.add(f[0])
    w.discard()
    assert not (tmp_path / "out/episode_0").exists()
    w.begin({})
    with pytest.raises(EmptyEpisodeError):
        w.end("success")                                   # 空 episode 不保存 (旧: "当前为空, 跳过")
    w.begin({})
    w.add(f[1])
    assert w.end("success") == tmp_path / "out/episode_0"
    assert next_free_index(tmp_path / "out") == 1
    w2 = AgilexRawWriter(tmp_path / "out", start_index=0)
    with pytest.raises(ContractError):
        w2.begin({})                                       # 不并入已有非空 episode 目录


def test_norm_grip_matches_legacy():
    from realstack.collect.writers.agilex_raw import norm_grip
    from realstack.tests.legacy_ref.raw_episode_writer import norm_grip as old
    for mm in (None, -5.0, 0.0, 2.0, 36.0, 70.0, 100.0):
        for o, c in ((None, None), (70.0, 2.0), (2.0, 70.0), (70.0, None)):
            assert norm_grip(mm, o, c) == old(mm, o, c)


def test_lerobot_begin_refuses_index_already_in_sidecar(tmp_path):
    """侧车已有 next_idx 但数据集未提交 (meta 写盘半途失败后重启) → begin 拒绝, 不让新 episode 继承旧 outcome。"""
    pytest.importorskip("lerobot")
    from realstack.collect.writers.lerobot import SIDECAR, LeRobotWriter
    w = LeRobotWriter(tmp_path / "ds", task=T, fps=30, cam_h=H, cam_w=W)
    side = tmp_path / "ds" / SIDECAR
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps({"episode_index": w.next_idx, "outcome": "success"}) + "\n", encoding="utf-8")
    with pytest.raises(ContractError, match="侧车已登记"):
        w.begin({})
    w.close()
