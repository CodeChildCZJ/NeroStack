"""AgileX 官方原始目录格式写盘器 (8 维 master/puppet JSON + cam_high/cam_wrist JPG)。

对标: experiments/agilex_route/record_b_raw.py::RawEpisodeWriter / norm_grip + 其主循环 recording 分支
      (@3f3693e, 冻结副本 tests/legacy_ref/raw_episode_writer.py)。落盘格式喂官方 data_sync → data_to_hdf5。
差异:
  * 输入是 SI 的 CollectFrame; 只在本写盘器边界换算 (realstack.core.units): 关节 deg = q_rad * (180/pi),
    夹爪 mm = gripper_m * 1000, 再按 norm_grip (给了 open/closed mm 则线性归一 [0,1], 否则 raw mm)。
  * master = leader 7 deg + norm(leader 夹爪); puppet = follower 7 deg + norm(follower 夹爪, None 回退 leader) (同旧)。
    leader 夹爪 None: 旧代码不会出现 (旧 CAN 解码短帧给 −1 mm, 照常写/归一); 新 ArmState 允许 None →
    抛 FrameRejected("leader_gripper_missing"), 该帧任何流都不写, episode 保持打开 (与 lerobot16 同一策略;
    旧 record_b_raw 里 `lg if lg is not None else 0.0` 的 0.0 兜底在旧数据通路上是死代码, 这里不再沿用)。
  * 数值 parity 口径 (P3-R1): 合成输入 (deg/mm 由 core.units 从同一 SI 值得到) 与旧写盘器 JSON/JPG 字节相等;
    真机链路 (CAN int mdeg → T2 解码 rad → 这里 deg) 与旧 `mdeg*0.001` 只保证 atol=1e-9 deg / mm, 不保证字节相等。
  * 各路 ts: CollectFrame.stamp(key) (stamps 缺省 = frame.t); 去重 (与该路上一次 ts 相等跳过) 与 ts ≤ 0 跳过
    规则逐行同旧; 文件名 `<ts:.6f>`; JPG = RGB→BGR 后 cv2.imwrite 默认参数 (同旧, 字节一致)。
  * 一个实例管多条 episode (begin/end), 目录 episode_<i>; begin 时目标目录已存在且非空 → ContractError
    (旧代码 mkdir exist_ok 会静默并入)。空 episode end() → 先自动 discard (rmtree 目录) 再抛 EmptyEpisodeError,
    可立刻 begin() 复用同一 index (旧: "当前为空, 跳过" 且留空目录)。discard = rmtree 该 episode 目录 (同旧 BACKSPACE)。
  * 新增 <out_dir>/realstack_episodes.jsonl 侧车 (每 episode 一行 outcome/计数/meta, flush + fsync), 放在 episode
    目录外, 不进官方转换输入。帧是边录边落盘的: 进程崩溃时会留下**没有侧车行的 episode_<i> 目录 = 孤儿**
    (未 end 也未 discard), T4/T6 启动/续录时必须检查并处置 (删除或标 unknown), 不得当成已保存 episode。
    cv2 在写图时 lazy import。
  * T4 追加 (向后兼容): end(outcome, extra=None) 的 extra 并入侧车该行 meta (不给 = 与之前逐字节相同);
    orphans() 列出孤儿目录 (只报告不删除), recorder 在 start / discard 后用它报警。
    侧车追加按 episode_index 幂等 (append_sidecar_once): fsync 失败 → end() 抛 → 重试不会写重复行。
  * 深度 (2026-11-11 加, 默认关; docs/orbbec_depth_design.md): depth_cams=("cam_high",) 时另写
    camera/depth/<cam>/<t_depth:.6f>.png (16-bit PNG, uint16 mm, 已对齐到该相机彩色, 0 = 无效), 文件名 = 深度
    自己的采集时刻 (同彩色命名规则), 按该时刻去重 (深度 5-10 fps, 只落真正的新帧); 开录时 set_camera_meta 给的
    内参写 camera/color/<cam>/config.json (官方 data_to_hdf5 注释掉的读取代码认的 "K" 键) 与
    camera/depth/<cam>/config.json。官方 nero_data_params.yaml 的 depth.names 为空 -> data_sync / data_to_hdf5
    完全不看这些文件 (转换结果不变); 深度进 hdf5 由 realstack/collect/depth_attach.py 事后挂。
    depth_cams 为空 (默认) -> 目录 / 文件 / counts / 侧车与之前逐字节相同。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from realstack.collect.base import (REASON_LEADER_GRIPPER_MISSING, CollectFrame, EmptyEpisodeError,
                                    FrameRejected, append_sidecar_once, sidecar_indices, writer_registry)
from realstack.core.errors import ContractError
from realstack.core.units import m2mm, rad2deg

SIDECAR = "realstack_episodes.jsonl"


def norm_grip(mm, open_mm, closed_mm):
    """raw mm → [0,1] (若给了 open/closed 边界), 否则原样 raw mm。(= 旧 norm_grip)"""
    if mm is None:
        return None
    if open_mm is None or closed_mm is None:
        return float(mm)
    lo, hi = (closed_mm, open_mm) if open_mm >= closed_mm else (open_mm, closed_mm)
    return float(np.clip((mm - lo) / (hi - lo + 1e-9), 0.0, 1.0))


def next_free_index(out_dir: Path) -> int:
    """= 旧 record_b_raw._next_index(out, None): 已有 episode_<n> 的最大 n + 1, 无则 0。"""
    existing = [int(d.name.split("_")[-1]) for d in Path(out_dir).glob("episode_*")
                if d.is_dir() and d.name.split("_")[-1].isdigit()]
    return (max(existing) + 1) if existing else 0


class _EpisodeDir:
    """一条 episode 的目录写盘 (= 旧 RawEpisodeWriter, 输入已是 deg/mm 与 BGR)。"""

    STREAMS = ("master", "puppet")
    CAMS = ("cam_high", "cam_wrist")

    def __init__(self, episode_dir: Path, depth_cams: tuple[str, ...] = ()):
        self.dir = episode_dir
        self.arm_dirs = {s: self.dir / "arm" / "jointState" / s for s in self.STREAMS}
        self.cam_dirs = {c: self.dir / "camera" / "color" / c for c in self.CAMS}
        self.depth_dirs = {c: self.dir / "camera" / "depth" / c for c in depth_cams}
        for d in (*self.arm_dirs.values(), *self.cam_dirs.values(), *self.depth_dirs.values()):
            d.mkdir(parents=True, exist_ok=True)
        dkeys = tuple(f"{c}_depth" for c in depth_cams)
        self.depth_write_errors = 0
        self._last_ts = {k: -1.0 for k in (*self.STREAMS, *self.CAMS, *dkeys)}
        self.counts = {k: 0 for k in (*self.STREAMS, *self.CAMS, *dkeys)}

    def write_arm(self, stream: str, ts: float, position) -> None:
        if ts <= 0 or ts == self._last_ts[stream]:
            return
        self._last_ts[stream] = ts
        n = len(position)
        rec = {"position": [float(x) for x in position], "velocity": [0.0] * n, "effort": [0.0] * n}
        with open(self.arm_dirs[stream] / f"{ts:.6f}.json", "w") as f:
            json.dump(rec, f)
        self.counts[stream] += 1

    def write_cam(self, cam: str, ts: float, bgr) -> None:
        if ts <= 0 or ts == self._last_ts[cam] or bgr is None:
            return
        import cv2
        self._last_ts[cam] = ts
        cv2.imwrite(str(self.cam_dirs[cam] / f"{ts:.6f}.jpg"), bgr)
        self.counts[cam] += 1

    def write_depth(self, cam: str, ts: float, mm) -> None:
        """16-bit PNG (uint16 mm)。同彩色: ts <= 0 / 与上次同 ts 跳过。"""
        key = f"{cam}_depth"
        if ts <= 0 or ts == self._last_ts[key] or mm is None:
            return
        import cv2
        self._last_ts[key] = ts
        if not cv2.imwrite(str(self.depth_dirs[cam] / f"{ts:.6f}.png"), mm, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"深度 PNG 写失败: {self.depth_dirs[cam] / f'{ts:.6f}.png'}")
        self.counts[key] += 1

    def write_camera_config(self, cam: str, meta: dict) -> None:
        """内参 -> camera/color/<cam>/config.json (+ 深度目录一份: 深度对齐到彩色时同一个 K; 原始深度
        (meta depth_aligned_to="depth", align=none) 时换成深度自己的 depth_K / 尺寸 / 畸变 + T_color_depth)。
        键: K (3x3 行主序展平 9 个, = 官方 data_to_hdf5 注释代码读的 data["K"]), width/height, distortion,
        extrinsic (手眼标定前为 null, 下游据此判断未标定; 不写 parent_frame, 免得被当成单位阵外参)。"""
        K = meta.get("K")
        rec = {"K": None if K is None else [float(x) for row in K for x in row],
               "width": meta.get("width"), "height": meta.get("height"),
               "distortion": meta.get("color_distortion"), "extrinsic": meta.get("extrinsic"),
               "frame": "color_optical", "source": meta.get("backend"), "serial": meta.get("serial"), "meta": meta}
        targets = [self.cam_dirs[cam]] + ([self.depth_dirs[cam]] if cam in self.depth_dirs else [])
        for d in targets:
            r = dict(rec)
            if d in self.depth_dirs.values():
                aligned_to = meta.get("depth_aligned_to", "color")
                r.update({"depth_unit": meta.get("depth_unit", "mm"), "depth_scale_m": meta.get("depth_scale_m", 0.001),
                          "aligned_to": aligned_to})
                if aligned_to == "depth":
                    DK = meta.get("depth_K")
                    r.update({"K": None if DK is None else [float(x) for row in DK for x in row],
                              "width": meta.get("depth_width"), "height": meta.get("depth_height"),
                              "distortion": meta.get("depth_distortion"), "frame": "depth_optical",
                              "T_color_depth": meta.get("T_color_depth")})
            (d / "config.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=float),
                                           encoding="utf-8")


@writer_registry.register("agilex_raw8")
class AgilexRawWriter:
    # 各路 (master/puppet/cam_high/cam_wrist) 按自身 ts 去重独立落盘 -> EpisodeRecorder 自动过采样轮询 (修相机丢帧)
    independent_streams = True

    def __init__(self, out_dir: Path, start_index: int = 0,
                 grip_open_mm: float | None = None, grip_closed_mm: float | None = None,
                 depth_cams: tuple[str, ...] | list[str] = ()):
        self.out_dir = Path(out_dir)
        self.index = int(start_index)
        self.grip_open_mm = grip_open_mm
        self.grip_closed_mm = grip_closed_mm
        bad = [c for c in depth_cams if c not in _EpisodeDir.CAMS]
        if bad:
            raise ContractError(f"AgilexRawWriter: depth_cams {bad} 不在 {_EpisodeDir.CAMS}")
        self.depth_cams = tuple(depth_cams)   # EpisodeRecorder 看这个决定要不要读深度 (空 = 旧行为)
        self._camera_meta: dict[str, dict] = {}
        self._ep: _EpisodeDir | None = None
        self._meta: dict = {}
        self._saved: list[int] = []

    @property
    def next_idx(self) -> int:
        """下一条 (或当前打开) episode 的 index (与 LeRobotWriter.next_idx 同名, UI 表头 ep# 用)。"""
        return int(self.index)

    @property
    def counts(self) -> dict:
        return dict(self._ep.counts) if self._ep is not None else {}

    def _norm(self, mm):
        return norm_grip(mm, self.grip_open_mm, self.grip_closed_mm)

    def begin(self, meta: dict) -> None:
        if self._ep is not None:
            raise ContractError("AgilexRawWriter.begin: 上一条 episode 未 end/discard")
        d = self.out_dir / f"episode_{self.index}"
        if self.index in self.saved_indices():
            raise ContractError(f"AgilexRawWriter.begin: 侧车已登记 episode_{self.index} (已保存过), 换 start_index")
        if d.exists() and any(d.iterdir()):
            raise ContractError(f"AgilexRawWriter.begin: {d} 已存在且非空, 拒绝并入 (换 start_index / out_dir)")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._ep = _EpisodeDir(d, self.depth_cams)
        self._meta = dict(meta or {})
        for cam, cm in self._camera_meta.items():
            self._ep.write_camera_config(cam, cm)

    def set_camera_meta(self, cam: str, meta: dict) -> None:
        """开录前由 EpisodeRecorder 调 (深度相机的内参); 之后每条 episode begin 时写 config.json。"""
        if cam not in _EpisodeDir.CAMS:
            raise ContractError(f"AgilexRawWriter.set_camera_meta: 未知相机 {cam}")
        self._camera_meta[cam] = dict(meta)

    @staticmethod
    def _bgr(rgb):
        import cv2
        return None if rgb is None else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def add(self, frame: CollectFrame) -> None:
        if self._ep is None:
            raise ContractError("AgilexRawWriter.add before begin")
        if frame.leader.gripper is None:
            raise FrameRejected(REASON_LEADER_GRIPPER_MISSING, "master[7] 无来源")
        l_mm = float(m2mm(frame.leader.gripper))
        f_mm = None if frame.follower.gripper is None else float(m2mm(frame.follower.gripper))
        lg = self._norm(l_mm)
        master = [float(x) for x in rad2deg(frame.leader.q)] + [lg]
        self._ep.write_arm("master", frame.stamp("master"), master)
        fg = f_mm if f_mm is not None else l_mm
        fgn = self._norm(fg)
        puppet = [float(x) for x in rad2deg(frame.follower.q)] + [fgn]
        self._ep.write_arm("puppet", frame.stamp("puppet"), puppet)
        for cam, rgb in (("cam_high", frame.high_rgb), ("cam_wrist", frame.wrist_rgb)):
            ts = frame.stamp(cam)
            if ts <= 0 or ts == self._ep._last_ts[cam] or rgb is None:
                continue                     # 先判跳过, 免得白做 RGB→BGR
            self._ep.write_cam(cam, ts, self._bgr(rgb))
        for cam in self.depth_cams:
            mm = frame.high_depth if cam == "cam_high" else frame.wrist_depth
            if mm is not None and frame.stamps is not None and f"{cam}_depth" in frame.stamps:
                try:  # 深度写坏不连累这一帧的彩色 / 关节 (它们已落盘): 只计数, 进侧车
                    self._ep.write_depth(cam, float(frame.stamps[f"{cam}_depth"]), mm)
                except OSError as e:
                    self._ep.depth_write_errors += 1
                    if self._ep.depth_write_errors == 1:
                        print(f"[AgilexRawWriter] 深度写盘失败 (之后同类只计数): {e!r}")

    def end(self, outcome: str, extra: dict | None = None) -> Path:
        """extra (T4 追加, 可选): 并入侧车该行的 meta (同名键覆盖 begin meta)。"""
        if self._ep is None:
            raise ContractError("AgilexRawWriter.end before begin")
        if sum(self._ep.counts.values()) == 0:
            self.discard()
            raise EmptyEpisodeError("AgilexRawWriter.end: empty episode (nothing written)")
        ep, idx = self._ep, self.index
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # 侧车行 = 本格式的"提交"标记; 按 episode_index 幂等 (fsync 失败后重试 end() 不会写出重复行)
        rec = {"episode_index": idx, "outcome": outcome, "counts": ep.counts,
               "grip_open_mm": self.grip_open_mm, "grip_closed_mm": self.grip_closed_mm,
               "meta": {**self._meta, **(extra or {})}}
        if self.depth_cams:  # 只在开了深度时多这一键 (默认侧车行逐字节不变)
            rec["depth_write_errors"] = ep.depth_write_errors
        append_sidecar_once(self.out_dir / SIDECAR, rec, retries=0)
        self._saved.append(idx)
        self._ep, self._meta = None, {}
        self.index += 1
        return ep.dir

    def discard(self) -> None:
        if self._ep is None:
            return
        try:
            shutil.rmtree(self._ep.dir)
        except Exception as e:
            print(f"[AgilexRawWriter.discard] rmtree warn: {e!r}")
        self._ep, self._meta = None, {}

    def saved_indices(self) -> set[int]:
        """侧车里登记过的 episode index (= 已保存)。坏行跳过。"""
        return sidecar_indices(self.out_dir / SIDECAR)

    def orphans(self) -> list[Path]:
        """(T4 追加) 孤儿 episode = out_dir 下非空、无侧车行、且不是当前打开的 episode_<i> 目录
        (崩溃残留或 discard rmtree 失败)。只报告, 不删除。"""
        if not self.out_dir.exists():
            return []
        saved = self.saved_indices()
        cur = self._ep.dir if self._ep is not None else None
        out = []
        for d in sorted(self.out_dir.glob("episode_*")):
            suf = d.name.split("_")[-1]
            if not (d.is_dir() and suf.isdigit()) or int(suf) in saved or d == cur:
                continue
            if any(d.iterdir()):
                out.append(d)
        return out

    def finalize(self) -> dict:
        """raw 格式无聚合统计 (由官方转换脚本算); 返回本实例保存的 episode 摘要。"""
        return {"episodes": len(self._saved), "episode_indices": list(self._saved),
                "out_dir": str(self.out_dir), "wrote": bool(self._saved)}
