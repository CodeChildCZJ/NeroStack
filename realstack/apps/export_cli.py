"""`realstack export`: RunRecord 目录 -> 训练数据集 (HG-DAgger 接管段 / RECAP 整条 rollout)。

对标: lerobot 数据集转换脚本 (一个命令吐一个数据集 + 元数据); AgileX 官方 raw 采集目录。
差异: 只做参数解析与报错格式, 逻辑全在 realstack.flywheel.export; ConfigError / ContractError -> 打印并返回 2
      (输出目录非空、leader_t 缺主臂列、视频对不上等); 帮助文本只用 ASCII + 中文 (GBK 终端)。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from realstack.core.errors import ConfigError, ContractError


def export_main(argv: list[str]) -> int:
    from realstack.flywheel.export import CONVENTIONS, FORMATS, SEGMENTS, export_runs
    ap = argparse.ArgumentParser(
        prog="realstack export",
        description="rollout 导出: RunRecord -> lerobot16 / agilex_raw8 + realstack_sidecar.parquet + manifest.json")
    ap.add_argument("--runs", nargs="+", required=True, help="一个或多个 RunRecord 目录")
    ap.add_argument("--out", required=True, help="输出目录 (必须不存在或为空; 不支持追加)")
    ap.add_argument("--format", choices=FORMATS, default="lerobot16")
    ap.add_argument("--convention", choices=CONVENTIONS, default="commanded_t",
                    help="动作约定: commanded_t = 实际下发 safe; follower_t1 = 下一拍从臂实测 (每段少一帧); "
                         "leader_t = 主臂原始读数 (需 extra_leader_q 列)")
    ap.add_argument("--segments", choices=SEGMENTS, default="all",
                    help="all = 整条 run (rollout, 结果只给尾段); teleop = 只导出连续接管段 (intervention, 每段一个 episode)")
    ap.add_argument("--task", default="pick the pink sponge and place it in the blue bucket")
    ap.add_argument("--min-segment-frames", type=int, default=10, help="短于此帧数的片段不导出 (记入 manifest)")
    ap.add_argument("--cam-h", type=int, default=480)
    ap.add_argument("--cam-w", type=int, default=640)
    ap.add_argument("--grip-open-mm", type=float, default=None, help="agilex_raw8: 夹爪归一上界 (不给 = raw mm)")
    ap.add_argument("--grip-closed-mm", type=float, default=None, help="agilex_raw8: 夹爪归一下界")
    ap.add_argument("--include-fault", action="store_true",
                    help="segments=all: 保留 FAULT 拍 (默认排除; commanded_t 下 FAULT 拍无 safe 仍会剔除)")
    a = ap.parse_args(argv)
    try:
        mp = export_runs([Path(r) for r in a.runs], Path(a.out), a.format, a.convention, a.segments, a.task,
                         min_segment_frames=a.min_segment_frames, cam_h=a.cam_h, cam_w=a.cam_w,
                         grip_open_mm=a.grip_open_mm, grip_closed_mm=a.grip_closed_mm,
                         include_fault=a.include_fault)
    except (ConfigError, ContractError) as e:
        print(f"[export] 失败: {e}", file=sys.stderr)
        return 2
    man = json.loads(mp.read_text(encoding="utf-8"))
    o = man["output"]
    print(f"[export] {o['episodes']} episodes / {o['frames']} frames -> {o['dir']} ({o['format']}, "
          f"{man['params']['convention']}, segments={man['params']['segments']})")
    if man["skipped_segments"]:
        print(f"[export] 跳过片段 {len(man['skipped_segments'])} 个 (见 manifest.skipped_segments)")
    if man["dropped_ticks"]:
        print(f"[export] 剔除拍: {man['dropped_ticks']}")
    print(f"[export] manifest: {mp}")
    return 0
