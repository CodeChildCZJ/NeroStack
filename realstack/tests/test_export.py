"""rollout 导出 (Plan 3 Task 7): RunRecord -> LeRobot16 / AgileXRaw8 + 侧车 + manifest。

对标: HG-DAgger 接管段聚合 / RECAP 整条 rollout + 结果; run 目录来自 T6 的 make_dagger_run (bench_ref_dagger 回放,
      第 50 拍 t 接管, 第 120 拍 b 交还 -> policy×50 blend×15 teleop×55 blend×15 policy×65)。
差异: 全部假硬件; 相机逐拍给不同的竖纹编码图 (high = 码 i, wrist = 码 255-i), 用来核对 tick -> 视频帧的映射。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from realstack.core.errors import ConfigError, ContractError  # noqa: E402
from realstack.flywheel.export import (ACTION_LABELS, IMAGE_SOURCE, OUTCOME_KEYS, RunInput, export_runs,  # noqa: E402
                                       frame_map, plan_run, read_outcome)
from realstack.tests.test_collect_app import make_dagger_run  # noqa: E402

TASK = "pick the pink sponge and place it in the blue bucket"
N = 200
TELEOP = list(range(65, 120))  # 接管 t@50 + blend×15 -> teleop 65..119


def _code_img(v: int, h=48, w=64) -> np.ndarray:
    """8 条竖纹 = v 的 8 个比特 (白 = 1); 有损编码 (mp4v / h264) + 缩放后仍可靠解码。"""
    img = np.zeros((h, w, 3), np.uint8)
    for b in range(8):
        if (v >> b) & 1:
            img[:, b * w // 8:(b + 1) * w // 8] = 255
    return img


def _decode_img(rgb: np.ndarray) -> int:
    """(H, W, 3) uint8 或 [0,1] float -> 竖纹码; 每条只看中间一半宽 (避开边缘振铃)。"""
    a = np.asarray(rgb, np.float64)
    if a.max() <= 1.0:
        a = a * 255
    h, w = a.shape[:2]
    v = 0
    for b in range(8):
        x0, x1 = b * w // 8, (b + 1) * w // 8
        q = (x1 - x0) // 4
        if a[:, x0 + q:x1 - q].mean() > 128:
            v |= 1 << b
    return v


def _frames(n=N, h=48, w=64):
    """high 第 i 张 = 码 i, wrist 第 i 张 = 码 255 - i (左右拆反会被发现)。"""
    return {"high": [_code_img(i, h, w) for i in range(n)], "wrist": [_code_img(255 - i, h, w) for i in range(n)]}


def _expected_code(tel, tick, cam="high"):
    """FakeCamera 第 seq 次 read 给第 (seq-1) % N 张图 (回放前有预读, seq 不从 1 开始)。"""
    i = (int(tel[f"seq_cam_{cam}"][tick]) - 1) % N
    return i if cam == "high" else 255 - i


@pytest.fixture(scope="module")
def dagger_run(tmp_path_factory):
    run, _, leader = make_dagger_run(tmp_path_factory.mktemp("runs"), video=True, cam_frames=_frames())
    return run, leader


def _tel(run):
    with np.load(run / "telemetry.npz") as z:
        return {k: z[k] for k in z.files}


def _old_run(src: Path, dst: Path) -> Path:
    """Plan 1 式旧运行: 同一 run 去掉 extra_* 列 (无主臂读数)。"""
    import shutil
    shutil.copytree(src, dst)
    tel = {k: v for k, v in _tel(dst).items() if not k.startswith("extra_")}
    np.savez(dst / "telemetry.npz", **tel)
    return dst


def _first_frame(ds) -> dict:
    """ds[0]; 本机两个视频后端都坏 (torchcodec 的 dll 加载失败 / torchvision.io 无 VideoReader, 环境问题与导出无关)
    时退回: 非图像字段取 ds.hf_dataset[0] (= ds[0] 的同一行), 图像用 av 解码该 episode mp4 的第 0 帧。"""
    try:
        return ds[0]
    except (RuntimeError, AttributeError, OSError, ImportError) as e:
        if "torchcodec" not in str(e) and "VideoReader" not in str(e):  # 只吞已知的两个后端故障
            raise
        import av
        import torch
        print(f"[test_export] ds[0] 视频解码后端不可用 ({type(e).__name__}), 改用 av 解码", file=sys.stderr)
        item = dict(ds.hf_dataset[0])
        for key in ds.meta.video_keys:
            with av.open(str(ds.root / ds.meta.get_video_file_path(0, key))) as c:
                rgb = next(c.decode(video=0)).to_ndarray(format="rgb24")
            item[key] = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return item


def _lerobot_parquet(out: Path, i: int = 0):
    import pandas as pd
    return pd.read_parquet(sorted((out / "data").rglob("*.parquet"))[i])


def _clone(src: Path, dst: Path, tel_fn=None, meta_fn=None, vt_fn=None, events: list | None = None) -> Path:
    """复制 run 目录并就地改 telemetry / meta / video_ticks (vt_fn 返回 None = 删掉 video_ticks.npy, 模拟旧 RunRecord)。"""
    import shutil
    shutil.copytree(src, dst)
    if tel_fn is not None:
        np.savez(dst / "telemetry.npz", **tel_fn(_tel(dst)))
    if meta_fn is not None:
        m = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
        meta_fn(m)
        (dst / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    if vt_fn is not None:
        vt = vt_fn(np.load(dst / "video_ticks.npy"))
        if vt is None:
            (dst / "video_ticks.npy").unlink()
        else:
            np.save(dst / "video_ticks.npy", vt)
    if events:
        with open(dst / "events.jsonl", "a", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")
    return dst


# =========================================================================== run 目录本身
def test_dagger_run_video_one_frame_per_tick(dagger_run):
    run, _ = dagger_run
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    tel = _tel(run)
    assert meta["n_video_frames"] == N == len(tel["tick"])
    assert (tel["seq_cam_high"] >= 0).all() and (tel["seq_cam_wrist"] >= 0).all()
    assert np.flatnonzero(tel["source"] == "teleop").tolist() == TELEOP


# =========================================================================== lerobot16
def test_teleop_segments_commanded_one_episode_open_with_lerobot(dagger_run, tmp_path):
    lerobot_ds = pytest.importorskip("lerobot.common.datasets.lerobot_dataset")
    run, _ = dagger_run
    out = tmp_path / "ds_teleop"
    mp = export_runs([run], out, "lerobot16", "commanded_t", "teleop", TASK)
    man = json.loads(mp.read_text(encoding="utf-8"))
    tel = _tel(run)
    # 1 个 episode, 帧数 = teleop 拍数
    assert man["output"]["episodes"] == 1 and man["output"]["frames"] == len(TELEOP)
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["total_episodes"] == 1 and info["total_frames"] == len(TELEOP)
    # 动作 = 实际下发 safe_q / safe_grip (deg / mm), state = 从臂实测
    df = _lerobot_parquet(out)
    act, st = np.stack(df["action"].to_numpy()), np.stack(df["observation.state"].to_numpy())
    np.testing.assert_allclose(act[:, :7], np.degrees(tel["safe_q"][TELEOP]), atol=1e-4)
    np.testing.assert_allclose(act[:, 7], tel["safe_grip"][TELEOP] * 1000, atol=1e-4)
    np.testing.assert_allclose(st[:, :7], np.degrees(tel["state_q"][TELEOP]), atol=1e-4)
    np.testing.assert_allclose(st[:, 7], tel["state_grip"][TELEOP] * 1000, atol=1e-4)
    # 侧车 source 列与 telemetry 一致
    import pandas as pd
    side = pd.read_parquet(out / "realstack_sidecar.parquet")
    assert list(side.columns) == ["episode_index", "frame_index", "run_dir", "tick", "t", "source", "safety_mode"]
    assert side["tick"].tolist() == TELEOP and side["frame_index"].tolist() == list(range(len(TELEOP)))
    assert side["source"].tolist() == tel["source"][side["tick"].to_numpy()].tolist()
    assert set(side["safety_mode"]) == {"RUNNING"}
    # 打开数据集读第一帧: 图像 = tick 65 的帧 (high 亮度 85, wrist 165), 已放大到 480x640
    ds = lerobot_ds.LeRobotDataset(f"local/{out.name}", root=out)
    assert len(ds) == len(TELEOP) and ds.num_episodes == 1
    f0 = _first_frame(ds)
    hi, wr = f0["observation.images.cam_high"], f0["observation.images.cam_wrist"]
    assert tuple(hi.shape) == (3, 480, 640) and tuple(wr.shape) == (3, 480, 640)
    # tick 65 的快照图 (high 左 / wrist 右; 经 mp4v -> 拆半 -> 放大 -> h264 两次有损, 竖纹码仍精确)
    assert _decode_img(hi.permute(1, 2, 0).numpy()) == _expected_code(tel, 65, "high")
    assert _decode_img(wr.permute(1, 2, 0).numpy()) == _expected_code(tel, 65, "wrist")
    np.testing.assert_allclose(f0["action"][:7].numpy(), np.degrees(tel["safe_q"][65]), atol=1e-4)
    # 每 episode json + manifest
    eps = json.loads((out / "realstack_episodes.json").read_text(encoding="utf-8"))
    e = eps[0]
    for k in ("outcome", "segment_kind", "segment_terminal", "run_outcome", "run_failure_type", "position",
              "profile", "policy", "ckpt", "collect_mode", "eval_session", "trial", "leader_gripper_scale",
              "action_label", "run_dir", "tick_start", "tick_end", "num_frames", "part_index", "n_parts",
              "is_run_tail"):
        assert k in e, k
    # P3-R4: 接管段 = intervention, 不继承 run 结果; run 结果在 run_outcome
    assert (e["outcome"], e["segment_kind"], e["segment_terminal"], e["run_outcome"]) == \
        ("intervention", "intervention", False, "unknown")
    assert (e["action_label"], e["collect_mode"]) == ("commanded_safe", "policy")
    assert e["policy"]["port"] == 9229 and e["profile"] == "bench_ref_dagger"
    assert (e["tick_start"], e["tick_end"], e["num_frames"]) == (65, 119, 55)
    assert e["source_counts"] == {"teleop": 55}
    for k in ("exporter_version", "exported_at", "image_source", "params", "inputs", "output",
              "skipped_segments", "dropped_ticks", "rejected_frames"):
        assert k in man, k
    assert man["image_source"] == IMAGE_SOURCE == "run_video_mp4v"
    assert man["params"]["convention"] == "commanded_t" and man["params"]["segments"] == "teleop"
    assert man["params"]["min_segment_frames"] == 10 and man["params"]["fps"] == 30
    inp = man["inputs"][0]
    assert inp["run_dir"] == str(run) and "git_hash" in inp and inp["profile"]["name"] == "bench_ref_dagger"
    assert len(inp["profile"]["sha256"]) == 64 and inp["n_ticks"] == N and inp["n_video_frames"] == N
    # 写盘器自己的侧车 (同采集) 也带结果与标签语义
    wside = [json.loads(x) for x in (out / "meta" / "realstack_episodes.jsonl").read_text("utf-8").splitlines()]
    assert wside[0]["outcome"] == "intervention" and wside[0]["meta"]["action_label"] == "commanded_safe"
    assert wside[0]["meta"]["run_outcome"] == "unknown"
    v = inp["video"]
    assert (v["mapping"], v["n_meta_video_frames"], v["n_file_frames"], v["n_mapped"]) == ("video_ticks", N, N, N)


def test_all_follower_t1_drops_last_frame_and_labels_next_state(dagger_run, tmp_path):
    pytest.importorskip("lerobot")
    run, _ = dagger_run
    out = tmp_path / "ds_all"
    man = json.loads(export_runs([run], out, "lerobot16", "follower_t1", "all", TASK,
                                 cam_h=48, cam_w=64).read_text(encoding="utf-8"))
    tel = _tel(run)
    assert man["output"]["episodes"] == 1 and man["output"]["frames"] == N - 1
    df = _lerobot_parquet(out)
    act = np.stack(df["action"].to_numpy())
    np.testing.assert_allclose(act[:, :7], np.degrees(tel["state_q"][1:]), atol=1e-4)
    np.testing.assert_allclose(act[:, 7], tel["state_grip"][1:] * 1000, atol=1e-4)
    import pandas as pd
    side = pd.read_parquet(out / "realstack_sidecar.parquet")
    assert side["tick"].tolist() == list(range(N - 1))
    assert side["source"].tolist() == tel["source"][: N - 1].tolist()  # policy / blend / teleop 全在
    assert set(side["source"]) == {"policy", "blend", "teleop"}
    eps = json.loads((out / "realstack_episodes.json").read_text(encoding="utf-8"))
    assert eps[0]["action_label"] == "follower_next" and eps[0]["source_counts"]["blend"] == 30
    e = eps[0]
    assert (e["segment_kind"], e["outcome"], e["segment_terminal"], e["is_run_tail"], e["n_parts"]) == \
        ("rollout", "unknown", True, True, 1)


def test_teleop_follower_t1_label_never_leaves_segment(dagger_run, tmp_path):
    pytest.importorskip("lerobot")
    run, _ = dagger_run
    out = tmp_path / "ds_tf"
    man = json.loads(export_runs([run], out, "lerobot16", "follower_t1", "teleop", TASK,
                                 cam_h=48, cam_w=64).read_text(encoding="utf-8"))
    tel = _tel(run)
    assert man["output"]["frames"] == len(TELEOP) - 1
    act = np.stack(_lerobot_parquet(out)["action"].to_numpy())
    # 帧 = 拍 65..118, 标签 = 拍 66..119 (都还在接管段内, 不取 120 的 blend 拍)
    np.testing.assert_allclose(act[:, :7], np.degrees(tel["state_q"][66:120]), atol=1e-4)


def test_leader_t_is_raw_leader_unscaled(dagger_run, tmp_path):
    pytest.importorskip("lerobot")
    run, leader = dagger_run
    out = tmp_path / "ds_leader"
    export_runs([run], out, "lerobot16", "leader_t", "teleop", TASK, cam_h=48, cam_w=64)
    act = np.stack(_lerobot_parquet(out)["action"].to_numpy())
    np.testing.assert_allclose(act[:, :7], np.tile(np.degrees(leader.q), (len(TELEOP), 1)), atol=1e-4)
    np.testing.assert_allclose(act[:, 7], 43.0, atol=1e-4)  # 主臂 0.043 m 原值
    eps = json.loads((out / "realstack_episodes.json").read_text(encoding="utf-8"))
    assert eps[0]["action_label"] == "leader_raw" == ACTION_LABELS["leader_t"]


# =========================================================================== 报错 / 结果 / 目录
def test_leader_t_on_old_run_without_extra_columns_errors_with_hint(dagger_run, tmp_path):
    run, _ = dagger_run
    old = _old_run(run, tmp_path / "old_run")
    out = tmp_path / "never"
    with pytest.raises(ConfigError) as ei:
        export_runs([old], out, "lerobot16", "leader_t", "teleop", TASK)
    msg = str(ei.value)
    assert "commanded_t" in msg and "follower_t1" in msg and "extra_leader_q" in msg
    assert not out.exists()  # 校验先于建写盘器, 不留半个数据集


def test_outcome_json_read_and_missing_is_unknown(dagger_run, tmp_path):
    run, _ = dagger_run
    assert read_outcome(run) == {"outcome": "unknown", "failure_type": None, "position": None,
                                 "eval_session": None, "trial": None}
    d = tmp_path / "r"
    d.mkdir()
    # 2b eval.session.record 写的原样格式
    from realstack.eval.session import EvalSession
    s = EvalSession.create(tmp_path / "sess", "s1", ["bench_ref_dagger"], ["p1"], 1)
    s.record("bench_ref_dagger", "p1", 0, d, "closed_empty")
    o = read_outcome(d)
    assert o == {"outcome": "closed_empty", "failure_type": "closed_empty", "position": "p1",
                 "eval_session": "s1", "trial": 0}
    assert tuple(o) == OUTCOME_KEYS
    (d / "outcome.json").write_text('{"outcome": "maybe"}', encoding="utf-8")
    with pytest.raises(ContractError):
        read_outcome(d)


def test_agilex_raw8_teleop_with_outcome(dagger_run, tmp_path):
    run, _ = dagger_run
    import shutil
    r2 = tmp_path / "run_ok"
    shutil.copytree(run, r2)
    (r2 / "outcome.json").write_text(json.dumps({"outcome": "success", "failure_type": None, "position": "p2",
                                                 "eval_session": "dag1", "trial": 3}), encoding="utf-8")
    out = tmp_path / "raw"
    man = json.loads(export_runs([r2], out, "agilex_raw8", "commanded_t", "teleop", TASK,
                                 cam_h=48, cam_w=64).read_text(encoding="utf-8"))
    assert man["output"]["episodes"] == 1 and man["output"]["frames"] == len(TELEOP)
    ep = out / "episode_0"
    tel = _tel(r2)
    masters = sorted((ep / "arm" / "jointState" / "master").glob("*.json"), key=lambda f: float(f.stem))
    assert len(masters) == len(TELEOP)
    m0 = json.loads(masters[0].read_text())["position"]  # master = 实际下发 (deg, raw mm)
    np.testing.assert_allclose(m0[:7], np.degrees(tel["safe_q"][65]), atol=1e-9)
    assert m0[7] == pytest.approx(tel["safe_grip"][65] * 1000)
    # 逐帧核对 tick -> 视频帧映射: 每张 jpg 的竖纹码 = 该拍快照的图 (左右没拆反)
    import cv2
    for cam in ("high", "wrist"):
        jpgs = sorted((ep / "camera" / "color" / f"cam_{cam}").glob("*.jpg"), key=lambda f: float(f.stem))
        assert len(jpgs) == len(TELEOP)
        got = [_decode_img(cv2.imread(str(f))) for f in jpgs]
        assert got == [_expected_code(tel, t, cam) for t in TELEOP], cam
    eps = json.loads((out / "realstack_episodes.json").read_text(encoding="utf-8"))
    assert (eps[0]["outcome"], eps[0]["run_outcome"], eps[0]["run_failure_type"], eps[0]["position"],
            eps[0]["eval_session"], eps[0]["trial"]) == ("intervention", "success", None, "p2", "dag1", 3)
    side = [json.loads(x) for x in (out / "realstack_episodes.jsonl").read_text("utf-8").splitlines()]
    assert side[0]["outcome"] == "intervention" and side[0]["meta"]["run_outcome"] == "success"


def test_refuses_non_empty_out_dir_and_bad_args(dagger_run, tmp_path):
    run, _ = dagger_run
    out = tmp_path / "busy"
    out.mkdir()
    (out / "x.txt").write_text("x")
    with pytest.raises(ConfigError, match="非空"):
        export_runs([run], out, "lerobot16", "commanded_t", "all", TASK)
    with pytest.raises(ConfigError):
        export_runs([run], tmp_path / "a", "hdf5", "commanded_t", "all", TASK)
    with pytest.raises(ConfigError):
        export_runs([run], tmp_path / "b", "lerobot16", "next_qpos", "all", TASK)
    with pytest.raises(ConfigError, match="没有可导出"):  # 55 拍 < 100 -> 全部跳过
        export_runs([run], tmp_path / "c", "lerobot16", "commanded_t", "teleop", TASK, min_segment_frames=100)
    assert not (tmp_path / "c").exists()


# =========================================================================== 分段 / 映射 单元
def _synthetic(source, mode=None, n_frames=None, **cols):
    T = len(source)
    tel = {"tick": np.arange(T), "t": np.arange(1, T + 1) / 30.0, "state_q": np.zeros((T, 7)),
           "state_grip": np.full(T, 0.04), "safe_q": np.zeros((T, 7)), "safe_grip": np.full(T, 0.04),
           "source": np.array(source, dtype="U16"),
           "safety_mode": np.array(mode or ["RUNNING"] * T, dtype="U16")}
    tel.update(cols)
    n = T if n_frames is None else n_frames
    fot, info = frame_map(tel, n, n, "ok", video_disabled=n_frames is not None)
    return RunInput(dir=Path("syn"), meta={}, tel=tel, outcome={}, frame_of_tick=fot, n_video_frames=n, fps=30.0,
                    video=info)


def test_teleop_segment_split_by_hold_and_short_segment_skipped():
    src = ["policy"] * 5 + ["teleop"] * 20 + ["hold"] * 3 + ["teleop"] * 12 + ["blend"] * 4 + ["teleop"] * 6
    p = plan_run(_synthetic(src), "commanded_t", "teleop", "lerobot16", 10)
    assert [(int(s.ticks[0]), int(s.ticks[-1])) for s in p.segments] == [(5, 24), (28, 39)]
    assert [(x["tick_start"], x["tick_end"], x["frames"]) for x in p.skipped] == [(44, 49, 6)]
    # follower_t1: 每段丢最后一帧, 标签 = 同段下一拍 (段 2 = 12 拍 -> 11 帧, 仍 >= 10)
    p1 = plan_run(_synthetic(src), "follower_t1", "teleop", "lerobot16", 10)
    assert [len(s.ticks) for s in p1.segments] == [19, 11]
    for s in p1.segments:
        np.testing.assert_array_equal(s.label_rows, s.ticks + 1)
        assert all(src[r] == "teleop" for r in s.label_rows)
    # teleop 拍但安全态 HOLD 也是边界
    mode = ["RUNNING"] * len(src)
    mode[15] = "HOLD"
    p2 = plan_run(_synthetic(src, mode), "commanded_t", "teleop", "lerobot16", 1)
    assert [(int(s.ticks[0]), int(s.ticks[-1])) for s in p2.segments][:2] == [(5, 14), (16, 24)]


def test_all_mode_nan_label_breaks_and_is_counted():
    src = ["policy"] * 30
    syn = _synthetic(src)
    syn.tel["safe_q"][12] = np.nan  # 安全链无输出
    syn.tel["safe_grip"][12] = np.nan
    p = plan_run(syn, "commanded_t", "all", "lerobot16", 5)
    assert [(int(s.ticks[0]), int(s.ticks[-1])) for s in p.segments] == [(0, 11), (13, 29)]
    assert p.dropped == {"nonfinite_label": 1}
    # follower_t1 不受 safe NaN 影响
    assert len(plan_run(syn, "follower_t1", "all", "lerobot16", 5).segments) == 1


def test_all_mode_excludes_fault_keeps_hold_starved_and_no_min_frames():
    src = ["policy"] * 3 + ["hold"] * 2 + ["starved"] * 2 + ["policy"] * 13
    mode = ["RUNNING"] * 20
    mode[3] = mode[4] = "HOLD"
    mode[16] = "FAULT"
    p = plan_run(_synthetic(src, mode), "follower_t1", "all", "lerobot16", 10)
    # FAULT 拍 16 断开; HOLD / starved 拍保留; 尾段 17..19 只有 3 拍 -> follower_t1 后 2 帧, 照样导出 (不套 min 10)
    assert [s.ticks.tolist() for s in p.segments] == [list(range(0, 15)), [17, 18]]
    assert p.dropped == {"fault": 1} and p.skipped == []
    p2 = plan_run(_synthetic(src, mode), "follower_t1", "all", "lerobot16", 10, include_fault=True)
    assert [s.ticks.tolist() for s in p2.segments] == [list(range(0, 19))] and p2.dropped == {}
    # 一拍的尾段在 follower_t1 下 0 帧 -> 记 skipped (empty_after_follower_t1_drop)
    mode[18] = "FAULT"
    p3 = plan_run(_synthetic(src, mode), "follower_t1", "all", "lerobot16", 10)
    assert [s["reason"] for s in p3.skipped] == ["empty_after_follower_t1_drop"] * 2  # 拍 17 / 19 各自一拍


def test_frame_map_rules():
    hs = np.array([1, 2, -1, 3, 4, 5])
    ws = np.array([1, 2, 3, -1, 4, 5])
    tel = {"tick": np.arange(6), "seq_cam_high": hs, "seq_cam_wrist": ws}
    assert frame_map(tel, 4, 4, "ok")[0].tolist() == [0, 1, -1, -1, 2, 3]
    with pytest.raises(ContractError, match="对不上"):  # 少帧且无 video_disabled = 中途丢帧
        frame_map(tel, 2, 2, "ok")
    fot, info = frame_map(tel, 2, 2, "ok", video_disabled=True)  # 视频中途坏了: 前缀
    assert fot.tolist() == [0, 1, -1, -1, -1, -1] and info["n_mapped"] == 2
    with pytest.raises(ContractError, match="meta"):  # meta 记的帧数 != 文件帧数
        frame_map(tel, 4, 5, "ok")
    with pytest.raises(ContractError):  # 多 1 帧但正常结束
        frame_map(tel, 5, 5, "ok")
    fot, info = frame_map(tel, 5, 5, "interrupted")  # 中断: 第 1 步写了帧, 第 6 步前停了
    assert fot.tolist() == [0, 1, -1, -1, 2, 3] and info["trailing_frame_dropped"] == 1
    # 11-20: Ctrl+C 落在写帧与计数之间 -> 文件比 meta 多 1 帧; 中断收尾时容忍 (按 meta 对齐), 正常结束 / 多 2 帧仍报错
    vt4 = np.array([0, 1, 4, 5])
    fot, info = frame_map(tel, 5, 4, "interrupted", video_ticks=vt4)
    assert fot.tolist() == [0, 1, -1, -1, 2, 3] and info["extra_trailing_file_frame"] == 1
    with pytest.raises(ContractError, match="meta"):
        frame_map(tel, 5, 4, "ok", video_ticks=vt4)
    with pytest.raises(ContractError, match="meta"):
        frame_map(tel, 6, 4, "interrupted", video_ticks=vt4)
    old = {"tick": np.arange(6)}
    assert frame_map(old, 6, None)[0].tolist() == list(range(6))
    with pytest.raises(ContractError):
        frame_map(old, 5, 5)
    # video_ticks (T7 fix 后的 RunRecord): 精确; 末尾 -1 只在中断/出错且只 1 帧时允许
    vt = np.array([0, 1, 4, 5, -1])
    assert frame_map(tel, 5, 5, "error", video_ticks=vt)[0].tolist() == [0, 1, -1, -1, 2, 3]
    with pytest.raises(ContractError):
        frame_map(tel, 5, 5, "ok", video_ticks=vt)
    with pytest.raises(ContractError):
        frame_map(tel, 4, 4, "ok", video_ticks=np.array([0, -1, 4, 5]))
    with pytest.raises(ContractError):  # 指向没有相机的拍
        frame_map(tel, 4, 4, "ok", video_ticks=np.array([0, 1, 2, 4]))
    p = plan_run(_synthetic(["policy"] * 6, n_frames=4, seq_cam_high=hs, seq_cam_wrist=ws),
                 "commanded_t", "all", "lerobot16", 1)
    assert p.dropped == {"no_video": 2} and [s.ticks.tolist() for s in p.segments] == [[0, 1], [4, 5]]


def test_agilex_drops_nonpositive_ts():
    syn = _synthetic(["policy"] * 12)
    syn.tel["t"] = np.arange(12) / 30.0  # 第 0 拍 t = 0
    p = plan_run(syn, "commanded_t", "all", "agilex_raw8", 1)
    assert p.dropped == {"nonpositive_ts": 1} and p.segments[0].ticks.tolist() == list(range(1, 12))
    assert plan_run(syn, "commanded_t", "all", "lerobot16", 1).dropped == {}


# =========================================================================== fix round 1
def test_leader_t_with_segments_all_is_refused(dagger_run, tmp_path):
    """P3-R4: policy / blend / hold 拍上的主臂读数是闲置值, 不能当标签。"""
    run, _ = dagger_run
    with pytest.raises(ConfigError) as ei:
        export_runs([run], tmp_path / "x", "lerobot16", "leader_t", "all", TASK)
    assert "--segments teleop" in str(ei.value) and "commanded_t" in str(ei.value)
    assert not (tmp_path / "x").exists()


def test_all_mode_split_by_fault_parts_and_terminal_outcome(dagger_run, tmp_path):
    run, _ = dagger_run

    def fault_at_100(tel):
        tel["safety_mode"] = tel["safety_mode"].copy()
        tel["safety_mode"][100] = "FAULT"
        return tel

    r = _clone(run, tmp_path / "run_fault", tel_fn=fault_at_100)
    (r / "outcome.json").write_text(json.dumps({"outcome": "dropped", "failure_type": "dropped", "position": "p1",
                                                "eval_session": "s", "trial": 0}), encoding="utf-8")
    out = tmp_path / "raw_all"
    man = json.loads(export_runs([r], out, "agilex_raw8", "commanded_t", "all", TASK, cam_h=48, cam_w=64,
                                 min_segment_frames=500).read_text(encoding="utf-8"))  # all 模式不套 min
    eps = json.loads((out / "realstack_episodes.json").read_text(encoding="utf-8"))
    # 拍 0 t=0 (agilex 剔除) -> 1..99 与 101..199 两段
    assert [(e["tick_start"], e["tick_end"]) for e in eps] == [(1, 99), (101, 199)]
    assert [(e["part_index"], e["n_parts"], e["is_run_tail"], e["segment_terminal"], e["outcome"]) for e in eps] == \
        [(0, 2, False, False, "non_terminal"), (1, 2, True, True, "dropped")]
    assert all(e["segment_kind"] == "rollout" and e["run_outcome"] == "dropped" and
               e["run_failure_type"] == "dropped" for e in eps)
    assert man["dropped_ticks"] == {"fault": 1, "nonpositive_ts": 1} and man["params"]["min_segment_frames"] is None
    assert man["inputs"][0]["tail_dropped"] is False
    import pandas as pd
    side = pd.read_parquet(out / "realstack_sidecar.parquet")
    assert "FAULT" not in set(side["safety_mode"]) and set(side["source"]) == {"policy", "blend", "teleop"}
    wside = [json.loads(x) for x in (out / "realstack_episodes.jsonl").read_text("utf-8").splitlines()]
    assert [w["outcome"] for w in wside] == ["non_terminal", "dropped"]


def _interrupted(tel):
    """中断在最后一拍的第 1 步之后: 视频有该帧, 遥测没有该拍。"""
    return {k: (v[:-1] if np.ndim(v) and len(v) == N else v) for k, v in tel.items()}


def _set_interrupted(m):
    m["end_status"] = "interrupted"
    m["n_ticks"] = N - 1


def test_interrupted_run_with_one_extra_video_frame_exports(dagger_run, tmp_path):
    run, _ = dagger_run
    for name, vt_fn in (("vt", lambda vt: np.r_[vt[:-1], -1]), ("old", lambda vt: None)):
        r = _clone(run, tmp_path / f"run_int_{name}", tel_fn=_interrupted, meta_fn=_set_interrupted, vt_fn=vt_fn)
        out = tmp_path / f"raw_int_{name}"
        man = json.loads(export_runs([r], out, "agilex_raw8", "commanded_t", "teleop", TASK, cam_h=48, cam_w=64)
                         .read_text(encoding="utf-8"))
        v = man["inputs"][0]["video"]
        assert v["trailing_frame_dropped"] == 1 and v["n_file_frames"] == N and v["n_mapped"] == N - 1, name
        assert v["mapping"] == ("video_ticks" if name == "vt" else "camera_seq")
        assert man["output"]["frames"] == len(TELEOP)
    # 同样多 1 帧但 end_status=ok -> 不是中断签名, 拒绝
    r = _clone(run, tmp_path / "run_int_ok", tel_fn=_interrupted, vt_fn=lambda vt: None)
    with pytest.raises(ContractError, match="对不上"):
        export_runs([r], tmp_path / "never", "agilex_raw8", "commanded_t", "teleop", TASK)


def test_mid_video_frame_loss_is_detected(dagger_run, tmp_path):
    run, _ = dagger_run

    def bump(m):
        m["n_video_frames"] = N + 3  # cv2 静默丢了 3 帧: meta 计数 > 文件
    r = _clone(run, tmp_path / "run_loss", meta_fn=bump)
    with pytest.raises(ContractError) as ei:
        export_runs([r], tmp_path / "never", "agilex_raw8", "commanded_t", "teleop", TASK)
    assert str(r) in str(ei.value) and f"meta.n_video_frames={N + 3}" in str(ei.value)
    # 旧 RunRecord (无 video_ticks): 帧少于相机拍数且没有 video_disabled 事件 -> 拒绝; 有事件 -> 前缀对齐
    r2 = _clone(run, tmp_path / "run_old_more_cam", vt_fn=lambda vt: None,
                tel_fn=lambda tel: {k: (np.r_[v, v[-1:]] if np.ndim(v) and len(v) == N else v) for k, v in tel.items()})
    with pytest.raises(ContractError, match="对不上"):  # 201 个相机拍, 200 帧, 无 video_disabled
        export_runs([r2], tmp_path / "never2", "agilex_raw8", "commanded_t", "teleop", TASK)
    r3 = _clone(r2, tmp_path / "run_old_disabled", events=[{"tick": 200, "t": 0, "kind": "video_disabled",
                                                            "data": {"reason": "x"}}])
    man = json.loads(export_runs([r3], tmp_path / "ok3", "agilex_raw8", "commanded_t", "teleop", TASK,
                                 cam_h=48, cam_w=64).read_text(encoding="utf-8"))
    assert man["inputs"][0]["video"]["video_disabled"] is True and man["inputs"][0]["video"]["n_mapped"] == N


def test_truncated_video_ticks_npy_is_contract_error_naming_run(dagger_run, tmp_path):
    run, _ = dagger_run
    r = _clone(run, tmp_path / "run_trunc")
    b = (r / "video_ticks.npy").read_bytes()
    (r / "video_ticks.npy").write_bytes(b[: len(b) // 2])  # 写到一半崩了
    with pytest.raises(ContractError) as ei:
        export_runs([r], tmp_path / "never", "agilex_raw8", "commanded_t", "teleop", TASK)
    assert str(r) in str(ei.value) and "video_ticks.npy" in str(ei.value)
    assert not (tmp_path / "never").exists()


def test_tail_part_fully_rejected_marks_tail_dropped(dagger_run, tmp_path, monkeypatch):
    """尾段每帧都被写盘器拒收 -> 不把终局结果挪给前一段; manifest.inputs[].tail_dropped = true。"""
    run, _ = dagger_run

    def fault_at_100(tel):
        tel["safety_mode"] = tel["safety_mode"].copy()
        tel["safety_mode"][100] = "FAULT"
        return tel
    r = _clone(run, tmp_path / "run_tail", tel_fn=fault_at_100)
    t_cut = float(_tel(r)["t"][101])
    from realstack.collect.base import FrameRejected
    from realstack.collect.writers.agilex_raw import AgilexRawWriter
    orig = AgilexRawWriter.add

    def add(self, frame):
        if frame.t >= t_cut:
            raise FrameRejected("leader_gripper_missing", "test")
        return orig(self, frame)
    monkeypatch.setattr(AgilexRawWriter, "add", add)
    out = tmp_path / "raw_tail"
    man = json.loads(export_runs([r], out, "agilex_raw8", "commanded_t", "all", TASK, cam_h=48, cam_w=64)
                     .read_text(encoding="utf-8"))
    eps = json.loads((out / "realstack_episodes.json").read_text(encoding="utf-8"))
    assert len(eps) == 1 and (eps[0]["part_index"], eps[0]["n_parts"], eps[0]["is_run_tail"],
                              eps[0]["segment_terminal"], eps[0]["outcome"]) == (0, 2, False, False, "non_terminal")
    assert man["inputs"][0]["tail_dropped"] is True
    assert man["rejected_frames"] == {"leader_gripper_missing": 99}
    assert [s["reason"] for s in man["skipped_segments"]] == ["all_frames_rejected"]


def test_dedup_runs_and_non_integer_hz(dagger_run, tmp_path):
    run, _ = dagger_run
    man = json.loads(export_runs([run, Path(str(run) + "/."), run], tmp_path / "dd", "agilex_raw8", "commanded_t",
                                 "teleop", TASK, cam_h=48, cam_w=64).read_text(encoding="utf-8"))
    assert len(man["inputs"]) == 1 and len(man["duplicate_runs_removed"]) == 2 and man["output"]["episodes"] == 1

    def hz(m):
        m["profile"]["control"]["hz"] = 29.5
    r = _clone(run, tmp_path / "run_hz", meta_fn=hz)
    with pytest.raises(ConfigError, match="整数"):
        export_runs([r], tmp_path / "never", "lerobot16", "commanded_t", "teleop", TASK)


def test_two_run_lerobot16_export_two_episodes_fps_and_stats(dagger_run, tmp_path):
    pytest.importorskip("lerobot")
    run, _ = dagger_run
    r2 = _clone(run, tmp_path / "run_b")
    out = tmp_path / "ds2"
    man = json.loads(export_runs([run, r2], out, "lerobot16", "commanded_t", "teleop", TASK, cam_h=48, cam_w=64)
                     .read_text(encoding="utf-8"))
    assert man["output"]["episodes"] == 2 and man["output"]["frames"] == 2 * len(TELEOP)
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert (info["fps"], info["total_episodes"], info["total_frames"]) == (30, 2, 2 * len(TELEOP))
    assert _lerobot_parquet(out, 0)["episode_index"].unique().tolist() == [0]
    p1 = _lerobot_parquet(out, 1)
    assert p1["episode_index"].unique().tolist() == [1] and p1["index"].iloc[0] == len(TELEOP)
    stats = json.loads((out / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert "action" in stats and "observation.state" in stats
    eps = json.loads((out / "realstack_episodes.json").read_text(encoding="utf-8"))
    assert [e["episode_index"] for e in eps] == [0, 1] and [e["run_dir"] for e in eps] == [str(run), str(r2)]
    import pandas as pd
    side = pd.read_parquet(out / "realstack_sidecar.parquet")
    assert side.groupby("episode_index").size().tolist() == [len(TELEOP)] * 2


# =========================================================================== CLI / 分层
def test_cli_export_runs_and_help(dagger_run, tmp_path):
    from realstack.apps.cli import main as cli_main
    run, _ = dagger_run
    out = tmp_path / "cli_raw"
    rc = cli_main(["export", "--runs", str(run), "--out", str(out), "--format", "agilex_raw8",
                   "--convention", "commanded_t", "--segments", "teleop", "--task", TASK])
    assert rc == 0 and (out / "manifest.json").is_file()
    assert cli_main(["export", "--runs", str(run), "--out", str(out), "--format", "agilex_raw8",
                     "--convention", "commanded_t", "--segments", "teleop", "--task", TASK]) == 2  # 非空目录
    env = {**os.environ, "PYTHONIOENCODING": "gbk"}
    r = subprocess.run([sys.executable, "-m", "realstack", "export", "--help"], capture_output=True, env=env,
                       cwd=str(Path(__file__).resolve().parents[2]))
    assert r.returncode == 0, r.stderr.decode("gbk", "replace")
    assert b"--convention" in r.stdout


def test_flywheel_export_does_not_import_apps_or_hw():
    import ast
    src = (Path(__file__).resolve().parents[1] / "flywheel" / "export.py").read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    assert not {m for m in mods if m.startswith(("realstack.apps", "realstack.hw"))}


def test_operator_discard_drops_current_or_previous_teleop_segment():
    """11-22 DAgger 撤销键 z: 接管中按 = 丢当前段; 交还后按 = 丢刚才那段; 按在太短被跳的段上不误伤前一段。"""
    src = (["policy"] * 5 + ["teleop"] * 20 + ["policy"] * 5 + ["teleop"] * 15 + ["policy"] * 5
           + ["teleop"] * 12 + ["policy"] * 3 + ["teleop"] * 4 + ["policy"] * 5)
    # 段: (5,24) (30,44) (50,61) 短段 (65,68)
    run = _synthetic(src)
    p = plan_run(run, "commanded_t", "teleop", "lerobot16", 10, discards=[])
    assert [(int(s.ticks[0]), int(s.ticks[-1])) for s in p.segments] == [(5, 24), (30, 44), (50, 61)]
    p = plan_run(run, "commanded_t", "teleop", "lerobot16", 10, discards=[40])   # 接管中按
    assert [int(s.ticks[0]) for s in p.segments] == [5, 50]
    p = plan_run(run, "commanded_t", "teleop", "lerobot16", 10, discards=[47, 48])  # 交还后连按两次
    assert [int(s.ticks[0]) for s in p.segments] == [50]
    assert [x["reason"] for x in p.skipped if x["reason"] == "operator_discarded"] == ["operator_discarded"] * 2
    p = plan_run(run, "commanded_t", "teleop", "lerobot16", 10, discards=[70])   # 按在短段之后: 丢短段, 不动 (50,61)
    assert [int(s.ticks[0]) for s in p.segments] == [5, 30, 50]
    p = plan_run(run, "commanded_t", "teleop", "lerobot16", 10, discards=[2])    # 还没接管过: 无效
    assert len(p.segments) == 3


def test_discard_ticks_reads_events(tmp_path):
    from realstack.flywheel.export import discard_ticks
    ev = [{"tick": 10, "kind": "intervention", "data": {"action": "takeover"}},
          {"tick": 33, "kind": "intervention", "data": {"action": "discard_last"}},
          {"tick": 40, "kind": "chunk", "data": {}}]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\nnot json\n", encoding="utf-8")
    assert discard_ticks(tmp_path) == [33]
    assert discard_ticks(tmp_path / "nope") == []
