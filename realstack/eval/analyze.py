"""运行分析器: 控制环时序/冻结占比、chunk 交接跳变、关节漂移、安全触发、来源时间线。

对标: 08-13 对 ref 1230 帧的手工控制环实测 (中位 33.6ms / 每 8 帧一次 200-250ms 停顿 = 43% 墙钟冻结);
      Kress-Gazit et al. 2024 要求报原始计数 k/n。
差异: 缺列一律 None -> 报告写 "N/A" 而不是崩 (旧 npz 无 chunk_index/source); 只依赖 numpy + core/config,
      旧 npz 的加载器由调用方 (apps) 注入, 不 import hw 层; 无 matplotlib, 只出 markdown + CSV。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

J7 = 6


@dataclass
class RunData:
    t: np.ndarray                              # (T,) 单调秒
    safe_deg: np.ndarray                       # (T,7) 下发关节 (deg)
    loop_dt: np.ndarray | None = None          # (T,) 每拍时长; None -> 由 t 差分
    chunk_index: np.ndarray | None = None
    source: np.ndarray | None = None
    safety_mode: np.ndarray | None = None
    safety_changes: np.ndarray | None = None   # 每拍 "a|b" 串
    name: str = ""


def load_run(path, legacy_loader: Callable | None = None) -> RunData:
    """RunRecord 目录 或 旧 traj_*.npz。legacy_loader(path)->对象含 t/safe_deg_mm (apps 注入 load_legacy_traj)。"""
    p = Path(path)
    if p.is_dir():
        with np.load(p / "telemetry.npz", allow_pickle=False) as z:
            d = {k: np.asarray(z[k]) for k in z.files}
        if "t" not in d or "safe_q" not in d or len(d["t"]) == 0:
            raise ValueError(f"{p}: telemetry.npz 无逐拍数据")
        g = lambda k: d.get(k)  # noqa: E731
        return RunData(t=d["t"], safe_deg=np.degrees(d["safe_q"][:, :7]), loop_dt=g("loop_dt"),
                       chunk_index=g("chunk_index"), source=g("source"), safety_mode=g("safety_mode"),
                       safety_changes=g("safety_changes"), name=p.name)
    if legacy_loader is None:
        with np.load(p, allow_pickle=False) as z:
            t, safe = np.asarray(z["t"], np.float64), np.asarray(z["safe"], np.float64)
    else:
        tr = legacy_loader(p)
        t, safe = np.asarray(tr.t, np.float64), np.asarray(tr.safe_deg_mm, np.float64)
    return RunData(t=t, safe_deg=safe[:, :7], name=p.stem)


def _dts(d: RunData) -> np.ndarray:
    t = np.asarray(d.t, np.float64)
    if d.loop_dt is not None:
        dt = np.asarray(d.loop_dt, np.float64)
        if np.isfinite(dt).all() and (dt > 0).mean() > 0.9:
            return dt
    dt = np.diff(t, prepend=np.nan)
    dt[0] = np.nanmedian(dt[1:]) if len(dt) > 1 else 0.0
    return dt


def _pct(x: np.ndarray, q: float):
    return float(np.percentile(x, q)) if len(x) else None


def report(data: RunData, dt_nominal: float) -> dict:
    dt = _dts(data)
    n = len(dt)
    ok = dt > 0
    dtv = dt[ok]
    total = float(dtv.sum())
    long_mask = ok & (dt > 2 * dt_nominal)
    frozen = float(dt[long_mask].sum())
    timing = {
        "n_ticks": n,
        "dt_median": _pct(dtv, 50), "dt_mean": float(dtv.mean()) if len(dtv) else None, "dt_p99": _pct(dtv, 99),
        "effective_hz": (1.0 / float(dtv.mean())) if len(dtv) and dtv.mean() > 0 else None,
        "total_s": total, "freeze_ticks": int(long_mask.sum()), "freeze_s": frozen,
        "freeze_ratio": frozen / total if total > 0 else float("nan"),
        "long_on_chunk_start": None,
    }
    ci = data.chunk_index
    if ci is not None:
        timing["long_on_chunk_start"] = (int((long_mask & (np.asarray(ci) == 0)).sum()), int(long_mask.sum()))

    q = np.asarray(data.safe_deg, np.float64)
    jump = None
    if ci is not None and n > 1:
        step = np.abs(np.diff(q, axis=0)).max(axis=1)   # step[i] = 交接到 tick i+1 的跳变
        at0 = np.asarray(ci)[1:] == 0
        h, o = step[at0], step[~at0]
        jump = {"handoff_n": int(len(h)), "other_n": int(len(o)),
                "handoff_p50": _pct(h, 50), "handoff_p99": _pct(h, 99),
                "other_p50": _pct(o, 50), "other_p99": _pct(o, 99)}

    t = np.asarray(data.t, np.float64)
    drift = None
    if n >= 2 and np.ptp(t) > 0:
        slope = np.array([np.polyfit(t, q[:, j], 1)[0] for j in range(q.shape[1])])
        delta = q[-1] - q[0]
        drift = {"slope_deg_s": slope.tolist(), "delta_deg": delta.tolist(),
                 "j7": {"slope_deg_s": float(slope[J7]), "delta_deg": float(delta[J7])}}

    safety = None
    if data.safety_changes is not None or data.safety_mode is not None:
        changes: dict[str, tuple] = {}
        if data.safety_changes is not None:
            cnt: dict[str, int] = {}
            for s in data.safety_changes:
                for lab in filter(None, str(s).split("|")):
                    cnt[lab] = cnt.get(lab, 0) + 1
            changes = {k: (v, n) for k, v in sorted(cnt.items())}
        timeline = []
        if data.safety_mode is not None:
            prev = "RUNNING"
            for i, m in enumerate(data.safety_mode):
                m = str(m)
                if m != prev and m in ("HOLD", "FAULT"):
                    timeline.append((m, i))
                prev = m
        safety = {"changes": changes, "timeline": timeline}

    source = None
    if data.source is not None:
        u, c = np.unique(np.asarray(data.source).astype(str), return_counts=True)
        source = {str(a): (int(b), n) for a, b in zip(u, c)}

    return {"name": data.name, "dt_nominal": dt_nominal, "timing": timing, "jump": jump,
            "drift": drift, "safety": safety, "source": source}


def _f(x, nd=3):
    return "N/A" if x is None else f"{x:.{nd}f}"


def report_markdown(rep: dict) -> str:
    T = rep["timing"]
    L = [f"# 运行分析: {rep['name']}", "", "## 控制环时序",
         f"- 拍数 {T['n_ticks']}, 总时长 {_f(T['total_s'], 2)} s, 有效频率 {_f(T['effective_hz'], 1)} Hz",
         f"- dt 中位/均值/p99: {_f(T['dt_median'] and T['dt_median'] * 1e3, 1)} / "
         f"{_f(T['dt_mean'] and T['dt_mean'] * 1e3, 1)} / {_f(T['dt_p99'] and T['dt_p99'] * 1e3, 1)} ms",
         f"- 冻结 (dt > 2x{rep['dt_nominal'] * 1e3:.1f}ms): {T['freeze_ticks']}/{T['n_ticks']} 拍, "
         f"{_f(T['freeze_s'], 2)}/{_f(T['total_s'], 2)} s = {T['freeze_ratio'] * 100:.1f}% 墙钟"]
    lc = T["long_on_chunk_start"]
    L.append("- 长拍落在 chunk_index==0: " + ("N/A" if lc is None else f"{lc[0]}/{lc[1]}"))
    L += ["", "## chunk 交接跳变 (deg, 逐拍最大关节差)"]
    J = rep["jump"]
    if J is None:
        L.append("- N/A (无 chunk_index)")
    else:
        L.append(f"- 交接拍 (n={J['handoff_n']}) p50/p99: {_f(J['handoff_p50'])} / {_f(J['handoff_p99'])}")
        L.append(f"- 其它拍 (n={J['other_n']}) p50/p99: {_f(J['other_p50'])} / {_f(J['other_p99'])}")
    L += ["", "## 关节漂移 (线性趋势 deg/s | 首尾差 deg)"]
    D = rep["drift"]
    if D is None:
        L.append("- N/A")
    else:
        for j, (s, dl) in enumerate(zip(D["slope_deg_s"], D["delta_deg"])):
            L.append(f"- j{j + 1}{' (历史问题轴)' if j == J7 else ''}: {s:+.3f} | {dl:+.2f}")
    L += ["", "## 安全层触发"]
    S = rep["safety"]
    if S is None:
        L.append("- N/A")
    else:
        L += [f"- {k}: {a}/{b} 拍" for k, (a, b) in S["changes"].items()] or ["- 无触发标签"]
        L.append("- 进入 HOLD/FAULT 的拍号: " + (", ".join(f"{m}@{i}" for m, i in S["timeline"]) or "无"))
    L += ["", "## 来源时间线"]
    if rep["source"] is None:
        L.append("- N/A")
    else:
        L += [f"- {k}: {a}/{b} 拍" for k, (a, b) in rep["source"].items()]
    return "\n".join(L) + "\n"


def write_csv(data: RunData, path, dt_nominal: float = 1 / 30) -> None:
    dt = _dts(data)
    q = np.asarray(data.safe_deg, np.float64)
    jump = np.concatenate([[np.nan], np.abs(np.diff(q, axis=0)).max(axis=1)]) if len(q) else np.zeros(0)
    n = len(dt)
    src = data.source if data.source is not None else [""] * n
    mode = data.safety_mode if data.safety_mode is not None else [""] * n
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("tick,loop_dt,jump_deg,source,mode\n")
        for i in range(n):
            f.write(f"{i},{dt[i]:.6f},{jump[i]:.6f},{src[i]},{mode[i]}\n")


def report_json(rep: dict) -> str:
    return json.dumps(rep, ensure_ascii=False, default=str, indent=2)


def chunk_report(run_dir) -> dict | None:
    """11-23: 推理 chunk 评估 (只读 events.jsonl + telemetry source): 往返延迟 / 断供 / RTC 迟到拼接跳变。
    策略驱动拍 = source in (policy, starved); 断供拍 = starved (新 chunk 没到, 臂停等)。没有 chunk 事件 -> None。"""
    import json
    p = Path(run_dir)
    ev = p / "events.jsonl"
    if not ev.is_file():
        return None
    rtt, late_jump, n_late = [], [], 0
    for line in ev.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        k, d = e.get("kind"), e.get("data") or {}
        if k == "chunk" and d.get("rtt_ms") is not None:
            rtt.append(float(d["rtt_ms"]))
        elif k == "rtc_late":
            n_late += 1
            if d.get("jump") is not None:
                late_jump.append(float(d["jump"]))
    if not rtt:
        return None
    pol = starved = None
    tel = p / "telemetry.npz"
    if tel.is_file():
        with np.load(tel, allow_pickle=False) as z:
            if "source" in z.files:
                s = np.asarray(z["source"]).astype(str)
                starved = int((s == "starved").sum())
                pol = int(((s == "policy") | (s == "starved")).sum())
    r = np.asarray(rtt)
    return {"n_chunks": len(r), "rtt_p50": float(np.median(r)), "rtt_p90": float(np.percentile(r, 90)),
            "rtt_max": float(r.max()), "policy_ticks": pol, "starved_ticks": starved,
            "starved_ratio": None if not pol else starved / pol, "rtc_late": n_late,
            "late_jump_p50": float(np.median(late_jump)) if late_jump else None,
            "late_jump_max": float(max(late_jump)) if late_jump else None}


def chunk_markdown(c: dict | None) -> str:
    if c is None:
        return "## 推理 chunk\n- N/A (没有 chunk 事件)\n"
    sr = "N/A" if c["starved_ratio"] is None else f"{c['starved_ratio'] * 100:.0f}%"
    verdict = ("正常" if c["rtt_p50"] < 300 and (c["starved_ratio"] or 0) < 0.05 else
               "偏慢: 断供多, 动作会停顿 / 拼接跳变, 这次的成败不宜算进模型对比")
    L = ["## 推理 chunk (延迟 / 断供 / 拼接)",
         f"- chunk 数 {c['n_chunks']}, 往返延迟 p50/p90/max: {c['rtt_p50']:.0f} / {c['rtt_p90']:.0f} / {c['rtt_max']:.0f} ms",
         f"- 断供 (新 chunk 没到, 臂停等): {c['starved_ticks']}/{c['policy_ticks']} 策略拍 = {sr}",
         f"- RTC 迟到拼接 {c['rtc_late']} 次, 拼接跳变 p50/max: {_f(c['late_jump_p50'], 1)} / {_f(c['late_jump_max'], 1)} deg",
         f"- 判断: {verdict}"]
    return "\n".join(L) + "\n"
