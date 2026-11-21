"""离线分析命令: `realstack analyze <run_dir|traj.npz> [--csv out.csv]`。

对标: lerobot 数据集可视化/统计脚本 (一个命令吐一份报告); 差异: 旧 npz 加载经 hw.replay.legacy_npz,
      由 apps 层注入 eval.analyze (eval 不能 import hw)。
      `realstack align-check <run_dir>`: 多流时间对齐检查 (eval.align), 旧运行无 stamp 列时打印"不可用"并返回 0。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from realstack.eval import analyze


def load_run_any(path) -> analyze.RunData:
    from realstack.hw.replay.legacy_npz import load_legacy_traj
    return analyze.load_run(path, legacy_loader=load_legacy_traj)


def nominal_dt(path: Path) -> float:
    """RunRecord 目录 -> 1 / meta.profile.control.hz (2026-11-10: 100 Hz 遥操跑按 1/30 判冻结会漏判); 旧 npz / 读不到 -> 1/30。"""
    import json
    try:
        hz = float(json.loads((path / "meta.json").read_text(encoding="utf-8"))["profile"]["control"]["hz"])
        return 1.0 / hz if hz > 0 else 1 / 30
    except Exception:  # noqa: BLE001 — 旧 traj npz / 缺 meta
        return 1 / 30


def analyze_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="realstack analyze", description="运行分析: 时序/交接跳变/漂移/安全触发")
    ap.add_argument("path", help="RunRecord 目录 或 旧 traj_*.npz")
    ap.add_argument("--csv", default=None, help="逐拍派生量 CSV 输出路径")
    ap.add_argument("--dt", type=float, default=None,
                    help="名义控制周期 (s); 缺省 = RunRecord meta 里 profile.control.hz 的倒数, 读不到再用 1/30")
    a = ap.parse_args(argv)
    if not Path(a.path).exists():
        print(f"路径不存在: {a.path}", file=sys.stderr)
        return 2
    if a.dt is None:
        a.dt = nominal_dt(Path(a.path))
    d = load_run_any(a.path)
    print(analyze.report_markdown(analyze.report(d, a.dt)))
    if a.csv:
        analyze.write_csv(d, a.csv, a.dt)
        print(f"CSV -> {a.csv}")
    return 0


def align_check_main(argv: list[str]) -> int:
    from realstack.eval import align
    ap = argparse.ArgumentParser(prog="realstack align-check",
                                 description="多流时间对齐检查: 各流偏移 / 相机间差 / 帧间隔 / 图像陈旧率")
    ap.add_argument("run_dir", help="RunRecord 目录 (含 telemetry.npz)")
    a = ap.parse_args(argv)
    if not Path(a.run_dir).is_dir():
        print(f"目录不存在: {a.run_dir}", file=sys.stderr)
        return 2
    print(align.report_text(align.check(Path(a.run_dir))))
    return 0
