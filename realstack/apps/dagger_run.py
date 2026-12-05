"""DAgger 采集一键启动 (2026-11-22 czj): 自动编号 tag + 任务预设 (端口 / 指令) + 结束时问保留还是丢 + 本轮累计。

    python -m realstack dagger s1                  # 插排 (默认任务 socket): tag 自动 dag_s1_01, 02, ...
    python -m realstack dagger s1 --port 9247      # 换模型
    python -m realstack dagger b2 --task block     # 蓝块任务
    python -m realstack dagger s1 --set control.speed_percent=40   # 其余同 run 的 --set

跑的时候 (控制台按键, 不需要任何窗口):
    t 接管 / b 交还 / z 撤销最近一段接管 (接管中按 = 丢当前段, 交还后按 = 丢刚才那段, 连按往前丢) / h 停 / g 恢复
    Ctrl+C 正常结束 (会写 telemetry, 才能导出; 别直接关终端)
结束后: 回车 = 保留, d = 整次丢掉 (挪到 runs/_discarded/, 没删)。
导出: python -m realstack.apps.dagger_export s1   (指令自动取自 run 记录, 被 z 撤销的段自动跳过)

对标: LeRobot record 的 --resume / 自动 episode 编号 + 录完 "rerecord" 键; HG-DAgger 只聚合接管段。
差异: 撤销是记事件 + 导出时过滤 (录制中不动文件); 整次丢弃 = 挪目录, 不删。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np


def default_runs_root() -> Path:
    """运行目录默认位置: NERO_RUNS_ROOT > 当前 checkout 的 runs/ > 当前工作目录 runs/ (避免写进 site-packages)。"""
    env = os.environ.get("NERO_RUNS_ROOT")
    if env:
        return Path(env).expanduser()
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "pyproject.toml").is_file() or (pkg_root / ".git").exists():
        return pkg_root / "runs"
    return Path.cwd() / "runs"


RUNS = default_runs_root()
TASKS = {
    "socket": ("plug the white charger into the socket closest to the power cord", 9246),
    "block": ("put the blue block on the blue plate", 9238),
}


def next_index(runs_root: Path, rnd: str) -> int:
    """runs/ 和 runs/_discarded/ 里 dag_<rnd>_NN 的最大 NN + 1 (丢掉的也占号, 编号不复用)。"""
    pat = re.compile(rf"_dag_{re.escape(rnd)}_(\d+)$")
    best = 0
    for root in (runs_root, runs_root / "_discarded"):
        if root.is_dir():
            for p in root.iterdir():
                m = pat.search(p.name)
                if m and p.is_dir():
                    best = max(best, int(m.group(1)))
    return best + 1


def count_segments(run_dir: Path, min_frames: int = 10) -> tuple[int, float, int]:
    """(保留段数, 保留秒数, 撤销次数) —— 与导出同口径 (teleop 且 RUNNING 的连续段, >= min_frames, 减去 z 撤销)。"""
    from realstack.flywheel.export import _runs_of, apply_discards, discard_ticks
    p = run_dir / "telemetry.npz"
    if not p.is_file():
        return 0, 0.0, 0
    with np.load(p, allow_pickle=False) as z:
        if not all(k in z.files for k in ("source", "safety_mode", "tick", "t")):
            return 0, 0.0, 0   # 11-23: 启动期就失败的 run (telemetry 只有空 tick 列) -> 没有可导出段, 不能让汇总崩
        src, mode, tick, t = (np.asarray(z[k]) for k in ("source", "safety_mode", "tick", "t"))
    ok = (src.astype(str) == "teleop") & (mode.astype(str) == "RUNNING")
    segs = _runs_of(ok)
    d = discard_ticks(run_dir)
    gone = apply_discards([int(tick[a]) for a, _ in segs], d)
    keep = [(a, b) for i, (a, b) in enumerate(segs) if i not in gone and b - a >= min_frames]
    return len(keep), float(sum(t[b - 1] - t[a] for a, b in keep)), len(d)


def round_summary(runs_root: Path, rnd: str) -> str:
    from realstack.apps.dagger_export import find_runs
    runs = find_runs(runs_root, rnd)
    n, sec, bad = 0, 0.0, 0
    for r in runs:
        if not (r / "telemetry.npz").is_file():
            bad += 1
            continue
        k, s, _ = count_segments(r)
        n, sec = n + k, sec + s
    extra = f", {bad} 次没写完 telemetry (导不了)" if bad else ""
    return f"本轮 {rnd}: {len(runs)} 次, 可导出接管段 {n} 段 / {sec:.0f} s{extra}"


def main(argv: list[str] | None = None, run_fn=None, ask=input) -> int:
    ap = argparse.ArgumentParser(prog="python -m realstack dagger", description=__doc__.splitlines()[0])
    ap.add_argument("round", help="轮次名, 如 s1 (tag 自动 dag_s1_NN)")
    ap.add_argument("--task", default="socket", choices=sorted(TASKS), help="任务预设 (决定指令和默认端口)")
    ap.add_argument("--port", type=int, default=None, help="推理端口 (默认按任务: socket 9246 / block 9238)")
    ap.add_argument("--host", default=None, help="推理 server (默认使用 profile 的 policy.host)")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V")
    ap.add_argument("--runs-root", default=None, help="运行记录根目录 (默认 NERO_RUNS_ROOT / runs)")
    a = ap.parse_args(argv)
    runs_root = Path(a.runs_root) if a.runs_root else default_runs_root()
    prompt, port = TASKS[a.task]
    port = a.port or port
    tag = f"dag_{a.round}_{next_index(runs_root, a.round):02d}"
    sets = [f"policy.port={port}", f"policy.prompt={prompt}"] + ([f"policy.host={a.host}"] if a.host else [])
    sets += [kv for grp in a.overrides for kv in grp]
    print(f"[dagger] tag={tag} task={a.task} port={port}")
    print("[dagger] 按键: t 接管 / b 交还 / z 撤销最近一段接管 / h 停 / g 恢复 / Ctrl+C 结束 (别直接关终端)")
    if run_fn is None:
        from realstack.apps import run as run_mod
        run_fn = run_mod.main
    status = run_fn(["--tag", tag, "--intervention", "--set", *sets])
    from realstack.apps import run as run_mod
    run_dir = getattr(run_mod, "LAST_RUN_DIR", None)
    if run_dir is None or not Path(run_dir).is_dir():
        print(f"[dagger] 运行结束 ({status}), 没找到 run 目录")
        return 1
    run_dir = Path(run_dir)
    k, s, nd = count_segments(run_dir)
    tel_ok = (run_dir / "telemetry.npz").is_file()
    print(f"[dagger] {run_dir.name}: 结束 ({status}); 可导出接管段 {k} 段 / {s:.0f} s, 撤销 {nd} 次"
          + ("" if tel_ok else "  [没有 telemetry.npz, 这次导不了]"))
    try:
        ans = ask("[dagger] 回车 = 保留这次, d = 整次丢掉: ").strip().lower()
    except EOFError:
        ans = ""
    if ans == "d":
        dst = runs_root / "_discarded" / run_dir.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run_dir), str(dst))
        print(f"[dagger] 已挪到 {dst} (没删, 要恢复挪回 runs/)")
    print("[dagger] " + round_summary(runs_root, a.round))
    print(f"[dagger] 下一次: python -m realstack dagger {a.round}" + (f" --task {a.task}" if a.task != "socket" else "")
          + (f" --port {a.port}" if a.port else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
