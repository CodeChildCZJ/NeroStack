"""多流时间对齐检查: 读 RunRecord 的 telemetry.npz (stamp_<流> / seq_<流>), 报各流相对拍时刻的偏移、相机间差、图像陈旧率。

对标: ROS message_filters ApproximateTime (各流带时间戳, 报告配对时间差) + UMI 的相机/位姿延迟对齐检查。
差异: 离线统计, 不在线配对/补偿; 时间戳口径 = 估计采集时刻 (arm = 臂读数 t_capture; cam_<name> = 帧 t_capture,
      有延迟标定时为 t_capture - latency), 与 t (拍开始时刻) 同一单调时钟; offset = t - stamp (正 = 数据比拍旧);
      图像陈旧率 = 相邻两拍 seq 相同 (同一帧被重复使用) 的拍数 k/n + Wilson 95% 区间 (只统计两拍 seq 都有效的);
      帧间隔 = seq 变化时相邻新帧 stamp 之差。无 stamp 列的旧运行 (Plan 1) -> {"available": False}, 不崩。
      只依赖 numpy 与 eval.stats, 不 import perception。
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np

from .stats import fmt_rate, wilson_ci


def _stats_ms(x_s: np.ndarray) -> dict:
    x = np.asarray(x_s, np.float64)
    x = x[np.isfinite(x)] * 1000.0
    if x.size == 0:
        return {"n": 0, "median_ms": None, "p90_ms": None, "p99_ms": None, "min_ms": None, "max_ms": None}
    return {"n": int(x.size), "median_ms": float(np.median(x)), "p90_ms": float(np.percentile(x, 90)),
            "p99_ms": float(np.percentile(x, 99)), "min_ms": float(x.min()), "max_ms": float(x.max())}


def _stale(seq: np.ndarray, stamp: np.ndarray | None) -> tuple[dict, dict]:
    seq = np.asarray(seq, np.int64)
    both = (seq[1:] >= 0) & (seq[:-1] >= 0)
    rep = both & (seq[1:] == seq[:-1])
    k, n = int(rep.sum()), int(both.sum())
    lo, hi = wilson_ci(k, n)
    stale = {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": (lo, hi)}
    if stamp is None:
        return stale, _stats_ms(np.zeros(0))
    new = np.flatnonzero(seq >= 0)
    if new.size:
        keep = np.concatenate([[True], seq[new[1:]] != seq[new[:-1]]])
        new = new[keep]
    return stale, _stats_ms(np.diff(np.asarray(stamp, np.float64)[new]))


def check(run_dir: Path) -> dict:
    p = Path(run_dir) / "telemetry.npz"
    if not p.exists():
        return {"available": False, "reason": f"no telemetry.npz in {run_dir}"}
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    stamp_keys = [k[len("stamp_"):] for k in d if k.startswith("stamp_")]
    if not stamp_keys or "t" not in d or len(d["t"]) == 0:
        return {"available": False, "reason": "no stamp_* columns (pre-Plan-2b run) or empty run"}
    t = d["t"].astype(np.float64)
    stamps = {k: d[f"stamp_{k}"].astype(np.float64) for k in stamp_keys}
    order = (["arm"] if "arm" in stamps else []) + sorted(k for k in stamps if k != "arm")
    cams = [k for k in order if k.startswith("cam_")]
    out: dict = {"available": True, "n_ticks": int(len(t)),
                 "streams": {k: _stats_ms(t - stamps[k]) for k in order},
                 "pairs": {f"{a}-{b}": _stats_ms(stamps[a] - stamps[b]) for a, b in combinations(cams, 2)},
                 "stale": {}, "frame_interval": {}}
    for k in sorted(f[len("seq_"):] for f in d if f.startswith("seq_")):
        out["stale"][k], out["frame_interval"][k] = _stale(d[f"seq_{k}"], stamps.get(k))
    return out


def _f(v) -> str:
    return "-" if v is None else f"{v:.1f}"


def report_text(rep: dict) -> str:
    if not rep.get("available"):
        return f"对齐检查不可用: {rep.get('reason', '')}"
    cols = ("n", "median_ms", "p90_ms", "p99_ms", "max_ms")
    head = f"{'':<22}" + "".join(f"{c:>11}" for c in cols)

    def rows(title: str, d: dict) -> list[str]:
        if not d:
            return []
        out = [title, head]
        for name, s in d.items():
            out.append(f"{name:<22}" + f"{s['n']:>11}" + "".join(f"{_f(s[c]):>11}" for c in cols[1:]))
        return out + [""]

    lines = [f"ticks: {rep['n_ticks']}", ""]
    lines += rows("各流偏移 offset = t - stamp (ms, 正 = 数据比拍旧; arm 的 stamp 是读起始时刻, 不含 CAN 读延迟)", rep["streams"])
    lines += rows("相机间差 stamp_a - stamp_b (ms)", rep["pairs"])
    lines += rows("帧间隔 (控制环采到的新帧之间, ms; 非相机自身帧周期)", rep["frame_interval"])
    if rep["stale"]:
        lines.append("图像陈旧率 (相邻拍 seq 相同, 同一帧被重复使用; 含正常抖动, 不是故障率)")
        for name, s in rep["stale"].items():
            lines.append(f"{name:<22}{fmt_rate(s['k'], s['n'])}")
    return "\n".join(lines).rstrip()
