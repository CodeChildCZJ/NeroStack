"""B 格式 raw 目录的深度 -> 官方 data_to_hdf5 产出的 data.hdf5 (事后挂上, 不改官方脚本)。

对标: 官方 data_to_hdf5.py (camera/color/<cam> = 相对文件名数组; camera/colorIntrinsic/<cam> 的读取代码被注释掉,
     所以现在是空数组) + 官方 data_sync.py 的"最近邻 + 每帧只用一次 (del [:idx+1])"同步。
差异 (2026-11-11 加, 设计见 docs/orbbec_depth_design.md):
  * 为什么不走官方 depth.names: data_sync 要求每个同步帧在 30 ms 内都有一帧深度且每帧深度只用一次 ->
    DCW 深度 5-10 fps 会把整条 episode 降到深度帧率 (彩色/关节被丢 2/3)。所以 nero_data_params.yaml 的
    depth.names 保持空 (官方转换结果逐字节不变), 本脚本在 data_to_hdf5 之后按彩色时间戳"挂"深度。
  * 配对 = hold-last (因果): 每个同步后的彩色帧取 t_depth <= t_color + slack 的最近一帧深度 (推理时策略也只能
    拿到"现在之前最新的深度"); 年龄 t_color - t_depth > max_age_s -> 该帧无深度 (文件名 "", age NaN)。
    深度文件可以被相邻几个彩色帧复用 (深度帧率低), 这是有意的, 年龄如实记在 camera/depthAge/<cam>。
  * 写入 (幂等, 已有同名数据集先删): camera/depth/<cam> (相对文件名, 与 camera/color/<cam> 同 dtype)、
    camera/depthAge/<cam> (float32 s)、camera/colorIntrinsic/<cam> + camera/depthIntrinsic/<cam> (3x3, 来自
    camera/color/<cam>/config.json 的 K; 深度对齐到彩色时同一个 K, 原始深度 (camera/depth/<cam>/config.json
    aligned_to=depth, align=none) 时深度内参取深度目录 config.json 的 K, attrs aligned_to 照抄)、camera/colorExtrinsic/<cam> 只在
    config.json 的 extrinsic 是 4x4 时才写 (未标定 = 保持官方的空数组, 下游据此判断"没外参")。
  * h5py 延迟 import (采集进程不需要)。
用法: python -m realstack.collect.depth_attach --raw <B 格式目录> [--max-age 0.3]   (先跑官方 data_sync + data_to_hdf5)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SLACK_S = 0.005   # 深度时刻比彩色晚这么点也算"之前" (两路时间戳各自的抖动)
H5_NAME = "data.hdf5"


def _stamp(name: str) -> float:
    base = Path(name).name
    return float(base[: base.rfind(".")])


def depth_index(depth_dir: Path) -> tuple[np.ndarray, list[str]]:
    """camera/depth/<cam>/*.png -> (升序时间戳, 文件名)。"""
    files = sorted(Path(depth_dir).glob("*.png"), key=lambda p: _stamp(p.name))
    return np.array([_stamp(p.name) for p in files], dtype=np.float64), [p.name for p in files]


def match_hold_last(color_ts, depth_ts, max_age_s: float, slack_s: float = SLACK_S) -> tuple[np.ndarray, np.ndarray]:
    """-> (每个彩色帧对应的深度下标 (-1 = 无), 年龄 s (无 = NaN))。depth_ts 须升序。"""
    color_ts = np.asarray(color_ts, np.float64)
    depth_ts = np.asarray(depth_ts, np.float64)
    idx = np.searchsorted(depth_ts, color_ts + slack_s, side="right") - 1
    age = np.full(color_ts.shape, np.nan, np.float64)
    ok = idx >= 0
    age[ok] = color_ts[ok] - depth_ts[idx[ok]]
    ok &= age <= max_age_s
    idx = np.where(ok, idx, -1)
    age[~ok] = np.nan
    return idx, age


def _names_like(ref_ds, names: list[str]):
    """与 camera/color/<cam> 同类的字符串数组 (官方是 bytes; 变长 str 也认)。-> (data, dtype)。"""
    import h5py
    if ref_ds.dtype.kind == "S":
        n = max([1] + [len(s.encode("utf-8")) for s in names])
        return np.array([s.encode("utf-8") for s in names], dtype=f"S{n}"), None
    return np.array(names, dtype=object), h5py.string_dtype("utf-8")


def _replace(f, key: str, data, dtype=None):
    if key in f:
        del f[key]
    return f.create_dataset(key, data=data, dtype=dtype)


def _load_config(cam_dir: Path) -> dict | None:
    try:
        return json.loads((cam_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def attach_depth(episode_dir, cams: list[str] | None = None, max_age_s: float = 0.3,
                 h5_name: str = H5_NAME) -> dict:
    """把 episode_dir/camera/depth/<cam>/ 的深度按 hold-last 挂到 episode_dir/<h5_name>。-> 每相机统计。
    cams=None -> episode_dir/camera/depth/ 下有的全部。没有 hdf5 / 没有该相机彩色数据集 -> FileNotFoundError / KeyError。"""
    import h5py
    ep = Path(episode_dir)
    h5 = ep / h5_name
    if not h5.is_file():
        raise FileNotFoundError(f"{h5} 不存在 (先跑官方 data_sync + data_to_hdf5)")
    if cams is None:
        droot = ep / "camera" / "depth"
        cams = sorted(d.name for d in droot.iterdir() if d.is_dir()) if droot.is_dir() else []
    stats: dict = {}
    with h5py.File(h5, "r+") as f:
        for cam in cams:
            ckey = f"camera/color/{cam}"
            if ckey not in f:
                raise KeyError(f"{h5} 里没有 {ckey}")
            cds = f[ckey]
            cnames = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in cds[()]]
            cts = np.array([_stamp(n) for n in cnames], np.float64)
            dts, dfiles = depth_index(ep / "camera" / "depth" / cam)
            idx, age = match_hold_last(cts, dts, max_age_s)
            rel = [f"camera/depth/{cam}/{dfiles[i]}" if i >= 0 else "" for i in idx]
            data, dt = _names_like(cds, rel)
            dcfg = _load_config(ep / "camera" / "depth" / cam)
            aligned_to = "color" if dcfg is None else str(dcfg.get("aligned_to", "color"))
            d = _replace(f, f"camera/depth/{cam}", data, dt)
            d.attrs.update({"unit": "mm", "dtype": "uint16 png", "aligned_to": aligned_to, "invalid": 0,
                            "pairing": "hold_last", "max_age_s": float(max_age_s)})
            _replace(f, f"camera/depthAge/{cam}", age.astype(np.float32))
            cfg = _load_config(ep / "camera" / "color" / cam)
            K = None if cfg is None else cfg.get("K")
            if K is not None and len(K) == 9:
                _replace(f, f"camera/colorIntrinsic/{cam}", np.asarray(K, np.float64).reshape(3, 3))
            # 深度内参: 对齐到彩色 = 彩色 K; 原始深度 (align=none) = 深度目录 config.json 的 K (= meta depth_K)
            DK = K if aligned_to == "color" else (None if dcfg is None else dcfg.get("K"))
            if DK is not None and len(DK) == 9:
                _replace(f, f"camera/depthIntrinsic/{cam}", np.asarray(DK, np.float64).reshape(3, 3))
            ext = None if cfg is None else cfg.get("extrinsic")
            if ext is not None and np.asarray(ext).size == 16:
                _replace(f, f"camera/colorExtrinsic/{cam}", np.asarray(ext, np.float64).reshape(4, 4))
            ok = idx >= 0
            stats[cam] = {"frames": int(len(cts)), "with_depth": int(ok.sum()), "depth_files": int(len(dts)),
                          "max_age_s": float(np.nanmax(age)) if ok.any() else None,
                          "intrinsic": K is not None}
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m realstack.collect.depth_attach",
                                 description="把 B 格式 raw 目录里的深度挂到官方 data_to_hdf5 的 data.hdf5")
    ap.add_argument("--raw", required=True, help="B 格式目录 (含 episode_*/data.hdf5)")
    ap.add_argument("--max-age", type=float, default=0.3, help="深度最多比彩色旧多少秒 (默认 0.3)")
    a = ap.parse_args(argv)
    eps = sorted(p for p in Path(a.raw).glob("episode_*") if (p / "camera" / "depth").is_dir())
    if not eps:
        print(f"[depth_attach] {a.raw} 下没有带 camera/depth 的 episode")
        return 1
    for ep in eps:
        print(f"[depth_attach] {ep.name}: {attach_depth(ep, max_age_s=a.max_age)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
