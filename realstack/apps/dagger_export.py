"""DAgger 一键导出 (2026-11-20 czj): 把一轮接管 run (tag 形如 dag_r1_01) 的接管段导成 B 原始格式, 并打摘要。

    python -m realstack.apps.dagger_export r1                 # 找 runs/*_dag_r1_* , 导到 nero_data/raw/dagger/r1
    python -m realstack.apps.dagger_export r1 --runs runs/A runs/B   # 显式指定 run

做的事 = realstack export --format agilex_raw8 --convention leader_t --segments teleop (只取 source==teleop 且 RUNNING
的拍, 每段连续接管一条 episode, <10 帧丢弃), 外加:
  * 没有 telemetry.npz 的 run (收尾被打断) 跳过并列出, 不让整批失败;
  * 采集时按 z 撤销的接管段自动跳过 (11-22); 指令默认取自 run 记录 (policy.prompt), 不再写死蓝块;
  * 摘要: 每个 run 几段 / 多少帧 / 多少秒, 被丢的短段。
之后在 A800 上: data_sync -> data_to_hdf5 -> trim_static_start --trim-end -> resample_uniform -> hdf5_to_lerobot
(--gripActionSource master, 夹爪 /100) = g100_h30_rtc 同口径, 再与原 48 条 1:1 混训 (要 czj 同意占卡)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_runs(runs_root: Path, rnd: str) -> list[Path]:
    hits = sorted(set(runs_root.glob(f"*_dag_{rnd}_*")) | set(runs_root.glob(f"*_dag_{rnd}")))
    return [p for p in hits if p.is_dir()]


def run_prompt(runs: list[Path]) -> str | None:
    """各 run meta.profile.policy.prompt; 不一致 / 缺失 -> 打印并返回 None (要显式 --task)。"""
    ps = {}
    for r in runs:
        try:
            ps[r.name] = ((json.loads((r / "meta.json").read_text(encoding="utf-8")).get("profile") or {})
                          .get("policy") or {}).get("prompt")
        except Exception:
            ps[r.name] = None
    vals = set(ps.values())
    if len(vals) != 1 or None in vals:
        print(f"[dagger] 各 run 的指令不一致或缺失, 用 --task 显式给: {ps}")
        return None
    task = vals.pop()
    print(f"[dagger] 指令 (取自 run 记录): {task}")
    return task


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m realstack.apps.dagger_export", description=__doc__.splitlines()[0])
    ap.add_argument("round", help="轮次名, 如 r1 (匹配 runs/*_dag_r1_*)")
    ap.add_argument("--runs", nargs="*", default=None, help="显式给 run 目录 (不按轮次名找)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=None, help="默认 nero_data/raw/dagger/<round> (必须不存在或为空)")
    ap.add_argument("--task", default=None, help="默认取 run 记录里的 policy.prompt (各 run 必须一致)")
    a = ap.parse_args(argv)

    runs = [Path(r) for r in a.runs] if a.runs else find_runs(Path(a.runs_root), a.round)
    if not runs:
        print(f"[dagger] 没找到 run: {a.runs_root}/*_dag_{a.round}_* (采集时 --tag dag_{a.round}_01 这样起名)")
        return 1
    ok = [r for r in runs if (r / "telemetry.npz").is_file()]
    bad = [r for r in runs if r not in ok]
    for r in bad:
        print(f"[dagger] 跳过 {r.name}: 没有 telemetry.npz (收尾被打断), 这条导不了")
    if not ok:
        return 1
    task = a.task or run_prompt(ok)
    if task is None:
        return 1
    out = Path(a.out) if a.out else ROOT / "nero_data" / "raw" / "dagger" / a.round
    from realstack.apps.export_cli import export_main
    rc = export_main(["--runs", *map(str, ok), "--out", str(out), "--format", "agilex_raw8",
                      "--convention", "leader_t", "--segments", "teleop", "--task", task])
    if rc != 0:
        return rc
    summarize(out)
    return 0


def summarize(out: Path) -> None:
    eps = []
    p = out / "realstack_episodes.jsonl"
    if p.is_file():
        eps = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    by_run: dict[str, list[int]] = {}
    for e in eps:
        run = Path(str((e.get("meta") or {}).get("run_dir", "?")).replace("\\", "/")).name
        by_run.setdefault(run, []).append(int((e.get("counts") or {}).get("puppet", 0)))
    print(f"\n[dagger] 导出 {len(eps)} 段接管 -> {out}")
    for run, ns in by_run.items():
        print(f"  {run}: {len(ns)} 段, {sum(ns)} 帧 ({sum(ns) / 30:.1f} s), 每段 {ns}")
    sk = man.get("skipped_segments") or []
    short = [x for x in sk if x.get("reason") != "operator_discarded"]
    undo = [x for x in sk if x.get("reason") == "operator_discarded"]
    if short:
        print(f"  丢掉的短段 (<10 帧): {len(short)}")
    if undo:
        print(f"  按 z 撤销的段: {len(undo)}")
    print("  下一步: 传到 A800 按 g100 口径转换 (trim --trim-end / 重采样 30 Hz / 夹爪=主臂命令 /100, 同 g100_h30_rtc) —— 交给 Claude")


if __name__ == "__main__":
    sys.exit(main())
