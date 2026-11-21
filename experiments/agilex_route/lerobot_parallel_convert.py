"""hdf5_to_lerobot 按 episode 切片并行 + 合并成一个 LeRobot v2.1 数据集 (方案 2, 2026-11-11)。

前提: raw 目录已跑过 data_sync + data_to_hdf5 (每个 episode_* 里有 data.hdf5; 这两步本来就快)。
流程:
  1. raw/episode_* 按名字排序, 轮流分到 K 个切片 (硬链接复制, 不占空间);
  2. K 个 hdf5_to_lerobot 子进程并行, 各写一个切片数据集;
  3. merge(): 按切片顺序拼接, 重排全局编号 ——
       parquet: episode_index -> 新号, index -> 全局帧号 (连续), frame_index / timestamp / task_index 不动
                (多指令: tasks 取并集, task_index 按文本重映射);
       meta/episodes.jsonl / episodes_stats.jsonl: episode_index 重排; stats 里 episode_index 改成新号,
                index 的 min/max/mean 平移 (std/count 不变);
       meta/info.json: total_episodes / total_frames / total_videos / total_chunks / splits 重算, 其余照抄
                (features 等必须所有切片一致);
       videos: 按新号硬链接 (同盘) 或复制。
  4. verify(): 帧号连续、每条 parquet 行数 = episodes.jsonl length、视频文件齐全、总数对得上。
同时记录 新号 <- (切片, 切片内号) (merge_map.json)。hdf5_to_lerobot 按 os.listdir 顺序编号 (不是 raw 编号),
所以和串行版对照要按内容配对 (见 compare_lerobot.py)。

对标: lerobot 新版 aggregate_datasets (0.1.0 没有); 差异: 只支持单 chunk 内 (<1000 条) 与同 features。

用法 (A800):
  python lerobot_parallel_convert.py --raw <raw> --out <dataset> --name local/x --instruction "..." \
      --shards 12 --script <.../hdf5_to_lerobot_fast.py> -- --actionMode next_qpos --jointsRad --gripOpenMm 76 --gripClosedMm 0
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _shift_stats(st: dict, new_ep: int, offset: int) -> dict:
    """offset = 新全局起点 - 原(切片内)全局起点。"""
    st = json.loads(json.dumps(st))
    if "episode_index" in st:
        e = st["episode_index"]
        for k in ("min", "max", "mean"):
            if k in e:
                e[k] = [float(new_ep) if isinstance(v, float) else new_ep for v in e[k]]
    if "index" in st:
        ix = st["index"]
        for k in ("min", "max", "mean"):
            if k in ix:
                ix[k] = [v + offset for v in ix[k]]
    return st


def merge(shards: list[Path], out: Path) -> list[dict]:
    """把切片数据集按顺序合并到 out (out 不能已存在)。返回 [{new, shard, old}]。"""
    import pandas as pd

    if out.exists():
        raise FileExistsError(out)
    infos = [json.loads((s / "meta/info.json").read_text(encoding="utf-8")) for s in shards]
    base = infos[0]
    for s, inf in zip(shards, infos):
        for k in ("codebase_version", "fps", "features", "data_path", "video_path", "chunks_size", "robot_type"):
            if inf.get(k) != base.get(k):
                raise ValueError(f"切片 {s} 的 {k} 与第一个切片不一致, 拒绝合并")
        if inf.get("total_chunks", 1) > 1:
            raise ValueError(f"切片 {s} 有多个 chunk, 本工具不支持")
    # 2026-11-20 晚: 支持多指令 —— 各切片 tasks 取并集 (按首次出现排序), parquet / stats 里的 task_index 按文本重映射
    tasks0: list[dict] = []
    tidx: dict[str, int] = {}
    remaps: list[dict[int, int]] = []
    for s in shards:
        rm = {}
        for t in _read_jsonl(s / "meta/tasks.jsonl"):
            if t["task"] not in tidx:
                tidx[t["task"]] = len(tasks0)
                tasks0.append({"task_index": len(tasks0), "task": t["task"]})
            rm[int(t["task_index"])] = tidx[t["task"]]
        remaps.append(rm)

    video_keys = [k for k, f in base["features"].items() if f.get("dtype") == "video"]
    tmp = out.with_name(out.name + ".merging")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "meta").mkdir(parents=True)
    eps_rows, stats_rows, mapping = [], [], []
    new_ep, offset = 0, 0
    for si, s in enumerate(shards):
        eps = sorted(_read_jsonl(s / "meta/episodes.jsonl"), key=lambda r: r["episode_index"])
        stats = {r["episode_index"]: r for r in _read_jsonl(s / "meta/episodes_stats.jsonl")}
        for r in eps:
            old = r["episode_index"]
            src = s / base["data_path"].format(episode_chunk=0, episode_index=old)
            df = pd.read_parquet(src)
            n = len(df)
            if n != r["length"]:
                raise ValueError(f"{src}: 行数 {n} != episodes.jsonl length {r['length']}")
            old_start = int(df["index"].iloc[0])        # 切片内全局帧号起点 (切片里第 2 条起不是 0)
            df["episode_index"] = new_ep
            df["index"] = range(offset, offset + n)
            if "task_index" in df:
                df["task_index"] = df["task_index"].map(remaps[si]).astype(df["task_index"].dtype)
            dst = tmp / base["data_path"].format(episode_chunk=0, episode_index=new_ep)
            dst.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(dst)
            for vk in video_keys:
                vs = s / base["video_path"].format(episode_chunk=0, video_key=vk, episode_index=old)
                _link_or_copy(vs, tmp / base["video_path"].format(episode_chunk=0, video_key=vk, episode_index=new_ep))
            eps_rows.append({**r, "episode_index": new_ep})
            st = stats[old]
            sst = _shift_stats(st["stats"], new_ep, offset - old_start)
            if "task_index" in sst:
                ti = sst["task_index"]
                for k in ("min", "max", "mean"):
                    if k in ti:
                        ti[k] = [float(remaps[si][int(round(v))]) if isinstance(v, float) else remaps[si][int(v)] for v in ti[k]]
            stats_rows.append({"episode_index": new_ep, "stats": sst})
            mapping.append({"new": new_ep, "shard": si, "old": old})
            new_ep += 1
            offset += n
    _write_jsonl(tmp / "meta/episodes.jsonl", eps_rows)
    _write_jsonl(tmp / "meta/episodes_stats.jsonl", stats_rows)
    _write_jsonl(tmp / "meta/tasks.jsonl", tasks0)
    info = dict(base)
    info.update(total_episodes=new_ep, total_frames=offset, total_videos=new_ep * len(video_keys),
                total_tasks=len(tasks0), total_chunks=1 if new_ep else 0, splits={"train": f"0:{new_ep}"})
    (tmp / "meta/info.json").write_text(json.dumps(info, indent=4, ensure_ascii=False), encoding="utf-8")
    (tmp / "merge_map.json").write_text(json.dumps(mapping, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.rename(out)
    return mapping


def verify(ds: Path) -> dict:
    import pandas as pd

    info = json.loads((ds / "meta/info.json").read_text(encoding="utf-8"))
    eps = _read_jsonl(ds / "meta/episodes.jsonl")
    stats = _read_jsonl(ds / "meta/episodes_stats.jsonl")
    vks = [k for k, f in info["features"].items() if f.get("dtype") == "video"]
    tasks = {int(t["task_index"]): t["task"] for t in _read_jsonl(ds / "meta/tasks.jsonl")}
    assert info.get("total_tasks", len(tasks)) == len(tasks), "info.json total_tasks 不符"
    assert [r["episode_index"] for r in eps] == list(range(len(eps))), "episodes.jsonl 编号不连续"
    assert [r["episode_index"] for r in stats] == list(range(len(eps))), "episodes_stats 编号不连续"
    nxt = 0
    for r in eps:
        e = r["episode_index"]
        df = pd.read_parquet(ds / info["data_path"].format(episode_chunk=0, episode_index=e))
        assert len(df) == r["length"], f"ep{e} 行数不符"
        assert (df["episode_index"] == e).all(), f"ep{e} parquet episode_index 不对"
        assert list(df["index"]) == list(range(nxt, nxt + len(df))), f"ep{e} 全局帧号不连续"
        assert list(df["frame_index"]) == list(range(len(df))), f"ep{e} frame_index 不对"
        if "task_index" in df and r.get("tasks"):
            assert sorted({tasks[int(t)] for t in df["task_index"].unique()}) == sorted(r["tasks"]), f"ep{e} task_index 和 episodes.jsonl 的指令对不上"
        ix = stats[e]["stats"].get("index")
        if ix:
            assert abs(ix["min"][0] - nxt) < 1e-6 and abs(ix["max"][0] - (nxt + len(df) - 1)) < 1e-6, f"ep{e} stats.index 未平移"
        for vk in vks:
            assert (ds / info["video_path"].format(episode_chunk=0, video_key=vk, episode_index=e)).is_file(), f"ep{e} 缺视频 {vk}"
        nxt += len(df)
    assert info["total_episodes"] == len(eps) and info["total_frames"] == nxt, "info.json 总数不符"
    assert info["total_videos"] == len(eps) * len(vks)
    return {"episodes": len(eps), "frames": nxt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--shards", type=int, default=12)
    ap.add_argument("--script", required=True, help="hdf5_to_lerobot(.py / _fast.py) 的路径")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", default=None, help="切片工作目录 (默认 <out>_shards)")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="-- 之后原样传给 hdf5_to_lerobot")
    a = ap.parse_args()
    extra = [x for x in a.extra if x != "--"]
    raw, out = Path(a.raw).resolve(), Path(a.out).resolve()
    work = Path(a.work).resolve() if a.work else out.with_name(out.name + "_shards")
    if out.exists():
        raise SystemExit(f"{out} 已存在")
    if work.exists():
        shutil.rmtree(work)
    eps = sorted((d for d in raw.iterdir() if d.is_dir() and d.name.startswith("episode_")),
                 key=lambda d: int(d.name.split("_")[-1]))
    missing = [d.name for d in eps if not (d / "data.hdf5").is_file()]
    if missing:
        raise SystemExit(f"缺 data.hdf5 (先跑 data_sync + data_to_hdf5): {missing[:5]}")
    k = max(1, min(a.shards, len(eps)))
    groups = [eps[i::k] for i in range(k)]
    t0 = time.time()
    procs = []
    for i, g in enumerate(groups):
        sraw = work / f"s{i:02d}" / "raw"
        for d in g:
            shutil.copytree(d, sraw / d.name, copy_function=os.link)
        log = open(work / f"s{i:02d}" / "log.txt", "w")
        cmd = [a.python, Path(a.script).name, "--datasetDir", str(sraw), "--type", "nero",
               "--targetDir", str(work / f"s{i:02d}" / "out"), "--datasetName", a.name,
               "--instruction", a.instruction, *extra]
        procs.append((i, g, subprocess.Popen(cmd, cwd=str(Path(a.script).parent), stdout=log, stderr=subprocess.STDOUT)))
    bad = []
    for i, g, p in procs:
        if p.wait() != 0:
            bad.append(i)
    print(f"[parallel] {k} 切片转换完成 {time.time() - t0:.0f}s; 失败切片: {bad}", flush=True)
    if bad:
        raise SystemExit(f"切片失败: {bad}, 日志在 {work}/sXX/log.txt")
    shards = [work / f"s{i:02d}" / "out" for i, _, _ in procs]
    t1 = time.time()
    mapping = merge(shards, out)
    res = verify(out)
    print(f"[merge] {res['episodes']} 条 {res['frames']} 帧, 合并+自检 {time.time() - t1:.0f}s; 总计 {time.time() - t0:.0f}s")
    print(f"[done] {out}  (切片工作目录 {work} 可删)")


if __name__ == "__main__":
    main()
