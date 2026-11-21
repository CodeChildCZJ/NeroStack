"""评测会话: 交错随机的试验计划 + 追加式结果 + 断点续跑 + k/n 报告。

对标: Kress-Gazit et al. 2024 / TRI LBM 评测 (随机化顺序、原始计数 + 区间); lerobot 无对应物。
差异: 每个 position 内按"块"随机交错各 profile (每块 = 各 profile 的第 i 次试验, 块内洗牌), 避免先跑完 A 再跑 B
      的时间漂移偏差; seed 可复现。results.jsonl 逐行追加并 flush, 重开即续; record 同时把 outcome.json
      写进该次 RunRecord 目录, 供数据导出读取。只依赖 eval 内部模块与标准库。
"""
from __future__ import annotations

import itertools
import json
import random
import time
from datetime import datetime
from pathlib import Path

from realstack.eval.record import git_info
from realstack.eval.stats import fisher_exact_two_sided, fmt_rate, wilson_ci

FAILURE_TYPES = ("misaligned", "closed_empty", "dropped", "collision", "timeout", "operator_stop", "other")
FAILURE_ZH = ("未对准", "闭空", "掉落", "碰撞", "超时", "人工停止", "其他")


class EvalSession:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.plan = json.loads((self.root / "plan.json").read_text(encoding="utf-8"))
        self.results_path = self.root / "results.jsonl"

    @classmethod
    def create(cls, root, name, profiles, positions, trials_per_cell, seed=0) -> "EvalSession":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        order = []
        for pos in positions:
            for i in range(trials_per_cell):
                block = list(profiles)
                rng.shuffle(block)
                order += [[p, pos, i] for p in block]
        plan = {"name": name, "profiles": list(profiles), "positions": list(positions),
                "trials_per_cell": int(trials_per_cell), "seed": seed, "order": order,
                "created_at": datetime.now().isoformat(timespec="seconds"), "git_hash": git_info().get("git_hash")}
        (root / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        (root / "results.jsonl").touch()
        return cls(root)

    @property
    def name(self) -> str:
        return self.plan["name"]

    def results(self) -> list[dict]:
        if not self.results_path.exists():
            return []
        return [json.loads(l) for l in self.results_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def next_trial(self):
        done = {(r["profile"], r["position"], r["trial"]) for r in self.results()}
        for p, pos, i in self.plan["order"]:
            if (p, pos, i) not in done:
                return (p, pos, i)
        return None

    def record(self, profile, position, trial, run_dir, outcome, note="") -> None:
        if outcome != "success" and outcome not in FAILURE_TYPES:
            raise ValueError(f"outcome 必须是 success 或 {FAILURE_TYPES}, 得到 {outcome!r}")
        row = {"profile": profile, "position": position, "trial": trial,
               "run_dir": str(run_dir) if run_dir else "", "outcome": outcome, "note": note, "t": time.time()}
        with open(self.results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        if run_dir and Path(run_dir).is_dir():
            (Path(run_dir) / "outcome.json").write_text(json.dumps({
                "outcome": outcome, "failure_type": None if outcome == "success" else outcome,
                "position": position, "eval_session": self.name, "trial": trial}, ensure_ascii=False),
                encoding="utf-8")

    @staticmethod
    def _cell(rows) -> dict:
        n = len(rows)
        k = sum(r["outcome"] == "success" for r in rows)
        lo, hi = wilson_ci(k, n)
        fails = {t: sum(r["outcome"] == t for r in rows) for t in FAILURE_TYPES}
        return {"k": k, "n": n, "ci": [lo, hi], "rate": fmt_rate(k, n),
                "failures": {t: c for t, c in fails.items() if c}}

    def report(self) -> dict:
        rows = self.results()
        out = {"name": self.name, "profiles": {}, "fisher": []}
        for p in self.plan["profiles"]:
            pr = [r for r in rows if r["profile"] == p]
            out["profiles"][p] = {"total": self._cell(pr),
                                  "positions": {pos: self._cell([r for r in pr if r["position"] == pos])
                                                for pos in self.plan["positions"]}}
        for a, b in itertools.combinations(self.plan["profiles"], 2):
            ta, tb = out["profiles"][a]["total"], out["profiles"][b]["total"]
            pv = fisher_exact_two_sided(ta["k"], ta["n"], tb["k"], tb["n"]) if ta["n"] and tb["n"] else None
            out["fisher"].append({"a": a, "b": b, "p": pv})
        return out

    def report_markdown(self) -> str:
        rep = self.report()
        positions = self.plan["positions"]
        L = [f"# 评测报告: {self.name}", "",
             f"git: {self.plan.get('git_hash')}  创建: {self.plan.get('created_at')}", "",
             "## 成功率 (k/n, Wilson 95% CI)", "",
             "| profile | " + " | ".join(positions) + " | 合计 |", "|---|" + "---|" * (len(positions) + 1)]
        for p, d in rep["profiles"].items():
            L.append(f"| {p} | " + " | ".join(d["positions"][pos]["rate"] for pos in positions)
                     + f" | {d['total']['rate']} |")
        L += ["", "## 失败类型计数", "",
              "| profile | " + " | ".join(f"{t}({z})" for t, z in zip(FAILURE_TYPES, FAILURE_ZH)) + " |",
              "|---|" + "---|" * len(FAILURE_TYPES)]
        for p, d in rep["profiles"].items():
            L.append(f"| {p} | " + " | ".join(str(d["total"]["failures"].get(t, 0)) for t in FAILURE_TYPES) + " |")
        L += ["", "## 两两比较 (合计, Fisher 精确检验双侧)", ""]
        for f in rep["fisher"]:
            L.append(f"- {f['a']} vs {f['b']}: " + ("p = %.4f" % f["p"] if f["p"] is not None else "n/a (无试验)"))
        return "\n".join(L) + "\n"
