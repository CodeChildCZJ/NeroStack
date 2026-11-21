"""把 telemetry.npz 导出成旧格式 traj_<stamp>_<tag>.npz, 让 vla/_analyze_smoke_traj.py 等旧分析器继续可用。

对标: experiments/agilex_route/client_b.py 的 np.savez(t, state, raw, safe, j*_bias, force_grip)。
差异: 旧格式单位 deg/mm float32 (内部 SI rad/m 换算); 旧 state/safe 为 8 维 (7 关节 + 夹爪); raw = model_action
      (模型空间 agilex_b8 本来就是 deg 关节 + mm 夹爪, 与旧 raw 同单位, 原样拷贝不换算; None → NaN); j*_bias 写 0、force_grip 写 NaN
      (新栈无此机制, 保持旧字段齐全)。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from realstack.core.units import M2MM, RAD2DEG


def _j8(q: np.ndarray, grip: np.ndarray) -> np.ndarray:
    return np.concatenate([q * RAD2DEG, grip[:, None] * M2MM], axis=1).astype(np.float32)


def to_legacy_traj(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    d = np.load(run_dir / "telemetry.npz")
    n = len(d["tick"])
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    tag = meta.get("tag", "run")
    stamp = run_dir.name[: -(len(tag) + 1)] if run_dir.name.endswith("_" + tag) else run_dir.name
    if n == 0:
        z = np.zeros((0, 8), np.float32)
        state, safe, raw = z, z, z
    else:
        state = _j8(d["state_q"], d["state_grip"])
        safe = _j8(d["safe_q"], d["safe_grip"])
        ma = d["model_action"].astype(np.float32)
        raw = np.full((n, 8), np.nan, np.float32)
        k = min(8, ma.shape[1])
        raw[:, :k] = ma[:, :k]
    t = d["t"].astype(np.float32) if n else np.zeros(0, np.float32)
    zeros = np.zeros(n, np.float32)
    out = run_dir / f"traj_{stamp}_{tag}.npz"
    np.savez(out, t=t, state=state, raw=raw, safe=safe,
             j2_bias=zeros, j4_bias=zeros, j7_bias=zeros, force_grip=np.full(n, np.nan, np.float32))
    return out
