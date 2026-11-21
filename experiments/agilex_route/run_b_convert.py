"""run_b_convert — 跑官方 data_sync→data_to_hdf5→hdf5_to_lerobot + 审计。

把 record_b_raw 录的 B 原始目录, 用【官方未改逻辑的】三脚本转成 LeRobot, 再审计:
  state=follower / action=leader / 夹爪 lead-lag (非 copycat) / NaN / 帧数 / 时长。

用法:
  python -m experiments.agilex_route.run_b_convert \
      --raw nero_data/pick_pink_sponge_b1_raw \
      --out nero_data/pick_pink_sponge_b1 \
      --name local/pick_pink_sponge_b1 \
      --task "pick pink sponge and place in blue bucket"
"""
from __future__ import annotations
import argparse
import glob
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent / "third_party" / "data_tools" / "scripts"
PY = sys.executable


def run(step, args):
    print(f"\n===== {step} =====\n  {' '.join(args)}")
    r = subprocess.run([PY] + args, cwd=str(SCRIPTS), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    print((r.stdout or "")[-2500:])
    if r.returncode != 0:
        print("STDERR:\n", (r.stderr or "")[-4000:])
        raise SystemExit(f"{step} FAILED rc={r.returncode}")
    print(f"[{step}] OK")


def audit(out: Path):
    print("\n===== AUDIT (parquet, 不解码视频) =====")
    pqs = sorted(glob.glob(str(out / "data" / "**" / "*.parquet"), recursive=True))
    print(f"episodes(parquet): {len(pqs)}")
    tot = 0
    for pq in pqs:
        df = pd.read_parquet(pq)
        st = np.stack(df["observation.state"].values).astype(float)
        ac = np.stack(df["action"].values).astype(float)
        tot += len(df)
        nan = int(np.isnan(st).sum() + np.isnan(ac).sum())
        # 夹爪 = dim7; 关节 = 0:7
        g_s, g_a = st[:, 7], ac[:, 7]
        joint_leadlag = float(np.mean(np.abs(ac[:, :7] - st[:, :7])))
        grip_leadlag = float(np.mean(np.abs(g_a - g_s)))
        overlap = float(np.mean(np.abs(g_a - g_s) < 0.5)) * 100  # 夹爪几乎重合的帧占比 (copycat 信号)
        print(f"\n{Path(pq).name}: frames={len(df)} dtype={st.dtype}")
        print(f"  state shape {st.shape}  action shape {ac.shape}  NaN={nan}")
        print(f"  关节 lead-lag mean|a-s|={joint_leadlag:.3f}deg  夹爪 lead-lag mean|a-s|={grip_leadlag:.2f}")
        print(f"  夹爪重合(|a-s|<0.5)占比={overlap:.0f}%  (高=copycat嫌疑; 低=正常主从跟随)")
        print(f"  state夹爪(follower) range [{g_s.min():.1f},{g_s.max():.1f}]  "
              f"action夹爪(leader) range [{g_a.min():.1f},{g_a.max():.1f}]")
        print(f"  state[0](follower) = {[round(float(x),1) for x in st[0]]}")
        print(f"  action[0](leader)  = {[round(float(x),1) for x in ac[0]]}")
    print(f"\n总帧 {tot}")
    print("[guide] NaN=0 good; transition-frame grip lead-lag>0 = follower/leader truly separated (NOT copycat)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default="local/pick_pink_sponge_b1")
    p.add_argument("--task", default="pick pink sponge and place in blue bucket")
    p.add_argument("--grip-open-mm", type=float, default=None)
    p.add_argument("--grip-closed-mm", type=float, default=None)
    a = p.parse_args()
    raw = Path(a.raw).resolve()
    out = Path(a.out).resolve()

    run("data_sync", ["data_sync.py", "--datasetDir", str(raw), "--type", "nero",
                      "--timeDiffLimit", "0.03"])
    run("data_to_hdf5", ["data_to_hdf5.py", "--datasetDir", str(raw), "--type", "nero"])
    if out.exists():
        shutil.rmtree(out)
    run("hdf5_to_lerobot", ["hdf5_to_lerobot.py", "--datasetDir", str(raw), "--type", "nero",
                            "--targetDir", str(out), "--datasetName", a.name,
                            "--instruction", a.task])
    audit(out)
    print(f"\n[DONE] converted -> {out}")
    print(f"   scp to Linux:  scp -r {out}  czj@127.0.0.1:~/.cache/huggingface/lerobot/{a.name}")


if __name__ == "__main__":
    main()
