"""realstack eval new|run|report: 评测会话命令行。

对标: Kress-Gazit et al. 2024 评测流程 (预注册顺序、逐次记录结果与失败类型); lerobot-eval 无真机人工判定环节。
差异: 真机成败由操作员在控制台判定 (s=成功, 1-7=失败类型); 每次试验调 run.main 并从 run.LAST_RUN_DIR 取
      RunRecord 目录; q 退出, 下次从断点继续。输入统一走 input() (测试可 monkeypatch)。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from realstack.eval.session import FAILURE_TYPES, FAILURE_ZH, EvalSession


def _ask_outcome():
    """返回 (outcome, note) 或 None (q 退出)。"""
    menu = " ".join(f"{i + 1}={t}({z})" for i, (t, z) in enumerate(zip(FAILURE_TYPES, FAILURE_ZH)))
    while True:
        s = input(f"结果? s=成功 / {menu} / q=退出 (可在后面加注释): ").strip()
        if not s:
            continue
        head, _, note = s.partition(" ")
        head = head.lower()
        if head == "q":
            return None
        if head == "s":
            return "success", note.strip()
        if head.isdigit() and 1 <= int(head) <= len(FAILURE_TYPES):
            return FAILURE_TYPES[int(head) - 1], note.strip()
        print("无效输入")


def _run_one(name, profile, pos, i, max_steps):
    from realstack.apps import run as run_mod
    argv = ["--profile", profile, "--tag", f"{name}_{profile}_{pos}_t{i}"]
    if max_steps is not None:
        argv += ["--max-steps", str(max_steps)]
    run_mod.LAST_RUN_DIR = None
    try:
        status = run_mod.main(argv)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as e:  # 运行失败也要让操作员记结果
        status = f"error: {e!r}"
    print(f"[eval] run 结束: {status}")
    return getattr(run_mod, "LAST_RUN_DIR", None)


def eval_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="realstack eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("--name", required=True)
    n.add_argument("--profiles", required=True)
    n.add_argument("--positions", required=True)
    n.add_argument("--trials", type=int, required=True)
    n.add_argument("--root", default="runs/eval")
    n.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("session_dir")
    r.add_argument("--max-steps", type=int, default=None)
    rp = sub.add_parser("report")
    rp.add_argument("session_dir")
    a = ap.parse_args(argv)

    if a.cmd == "new":
        d = Path(a.root) / a.name
        s = EvalSession.create(d, a.name, a.profiles.split(","), a.positions.split(","), a.trials, a.seed)
        print(f"[eval] 已创建 {d} ({len(s.plan['order'])} 次试验)")
        return 0
    s = EvalSession(Path(a.session_dir))
    if a.cmd == "report":
        md = s.report_markdown()
        print(md)
        (s.root / "report.md").write_text(md, encoding="utf-8")
        (s.root / "report.json").write_text(json.dumps(s.report(), ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    total = len(s.plan["order"])
    while True:
        t = s.next_trial()
        if t is None:
            print("[eval] 全部试验完成, 用 realstack eval report 生成报告")
            break
        profile, pos, i = t
        x = input(f"[{len(s.results()) + 1}/{total}] 把海绵放到 {pos} (profile={profile}, trial={i}), 回车开始 (q 退出): ")
        if x.strip().lower() == "q":
            break
        run_dir = _run_one(s.name, profile, pos, i, a.max_steps)
        res = _ask_outcome()
        if res is None:
            print("[eval] 本次未记录, 退出")
            break
        s.record(profile, pos, i, run_dir, res[0], res[1])
    return 0
