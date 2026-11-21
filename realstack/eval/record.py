"""RunRecord: 一次运行一个自描述目录 (meta.json / events.jsonl / telemetry.npz / video.mp4)。

对标: LeRobot LeRobotDataset 的"一次 record 一个目录 + 元数据"; experiments/agilex_route/client_b.py 的 _Mp4Recorder
      (mp4 开不了永久放弃、close 先 release)。评测规范见 Kress-Gazit et al. 2024。
差异: 额外保存 profile 快照 + git hash + 工作区是否干净 (复现用); 事件逐条 flush (崩溃也留痕);
      mp4 写入器可注入 (测试失败路径); 只依赖 core, 不 import 其它层。
      telemetry.npz 附加列 stamp_<流> / seq_<流> (每拍多流采集时刻与相机帧序号, 供 eval.align; 旧导出不读)。
      Plan 3 T6: TickRecord.extra -> extra_<k> 列 (标量 float64 (T,), 数组 float64 (T, n); 某拍缺该键 -> NaN);
      没有任何拍带 extra 时一列都不加 (旧 profile 的 telemetry.npz 键集与内容不变)。extra_meta: 构造时并入
      meta.json 的附加字段 (如 collect_mode = policy / software_teleop, 供导出与"能否混训"分析)。
      Plan 3 T7 fix: 每帧写之前 resize 到首帧尺寸 (cv2 VideoWriter 对尺寸不符的帧**静默丢弃**, 只打 WARN,
      n_video_frames 却照加 -> tick 与视频帧错位); video_ticks.npy = 每个视频帧对应的 tick (写帧之后本 run 没有
      再记 tick 的帧 = -1, 如中断在第 1 步与第 6 步之间), 供 flywheel.export 精确对齐。telemetry.npz 键不变。
      fix round 2: 每种新尺寸首次 resize 发 video_frame_resized{from_shape, to_shape, tick, frame_index} 事件,
      meta.n_resized_frames 计数; video_ticks.npy 原子写 (临时文件 + os.replace), 失败 -> video_ticks_save_failed
      事件 (尽力) + stderr 警告。
"""
from __future__ import annotations

import contextlib
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from realstack.core.events import LoopEvent, TickRecord

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

REPO_ROOT = Path(__file__).resolve().parents[2]
_STR_COLS = ("source", "safety_mode")  # 定长 U16


def _git(*args: str):
    try:
        r = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return None
        return r.stdout
    except Exception:
        return None


def git_info() -> dict:
    head = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_hash": head.strip() if head else None,
        "git_clean": (status.strip() == "") if status is not None else None,
    }


def _default_writer(path: str, fps: float, size: tuple[int, int]):
    return cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def _nan_or(x) -> float:
    return float("nan") if x is None else float(x)


def _stamp_cols(rs: list[TickRecord]) -> dict:
    """每拍多流时间戳 -> stamp_<流> (float64, 缺失 NaN) 与 seq_<流> (int64, 缺失 -1); 无任何 stamp 的旧运行不写。"""
    out = {}
    s_keys = sorted({k for r in rs for k in r.stamps})
    q_keys = sorted({k for r in rs for k in r.seqs})
    for k in s_keys:
        out[f"stamp_{k}"] = np.array([_nan_or(r.stamps.get(k)) for r in rs], np.float64)
    for k in q_keys:
        out[f"seq_{k}"] = np.array([int(r.seqs.get(k, -1)) for r in rs], np.int64)
    return out


def _extra_cols(rs: list[TickRecord]) -> dict:
    """TickRecord.extra -> extra_<k>: 标量 -> (T,) float64; 数组 -> (T, n) float64 (n = 首个出现值的长度);
    某拍缺该键 -> NaN。没有任何 extra -> {} (不加列)。"""
    out = {}
    keys = sorted({k for r in rs for k in (getattr(r, "extra", None) or {})})
    for k in keys:
        first = next(r.extra[k] for r in rs if k in (r.extra or {}))
        if np.ndim(first) == 0:
            out[f"extra_{k}"] = np.array([_nan_or((r.extra or {}).get(k)) for r in rs], np.float64)
            continue
        n = int(np.size(first))
        col = np.full((len(rs), n), np.nan)
        for i, r in enumerate(rs):
            v = (r.extra or {}).get(k)
            if v is not None:
                col[i] = np.asarray(v, np.float64).reshape(n)
        out[f"extra_{k}"] = col
    return out


@contextlib.contextmanager
def _defer_sigint():
    """主线程里: 期间收到的 SIGINT 只记下 (yield 的列表非空 = 收到过), 不打断; 非主线程 / 装不了 handler -> 不做事。"""
    got: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield got
        return
    try:
        old = signal.signal(signal.SIGINT, lambda *_: got.append(1))
    except (ValueError, OSError):
        yield got
        return
    try:
        yield got
    finally:
        signal.signal(signal.SIGINT, old)


class RunRecord:
    def __init__(self, root: Path, tag: str, snapshot: dict, video: bool, fps: float, clock,
                 writer_factory: Callable | None = None, extra_meta: dict | None = None):
        self.clock = clock
        self.fps = float(fps)
        self.tag = tag
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base, k = self.stamp, 1
        while (Path(root) / f"{self.stamp}_{tag}").exists():   # 同秒同 tag 不共用目录
            k += 1
            self.stamp = f"{base}-{k}"
        self.dir = Path(root) / f"{self.stamp}_{tag}"
        self.dir.mkdir(parents=True)
        self._t0 = clock.now()
        self._writer_factory = writer_factory or _default_writer
        self._w = None
        self._video_dead = not video
        self.n_frames = 0
        self._frame_ticks: list[int] = []   # Plan 3 T7: 每帧对应 tick (-1 = 尚未/再没有 log_tick)
        self._frame_pending = False
        self._size: tuple[int, int] | None = None  # 首帧 (w, h); 之后每帧 resize 到它
        self.n_resized_frames = 0
        self._resized_shapes: set[tuple[int, int]] = set()  # 已报过 video_frame_resized 的源尺寸
        self._ticks: list[TickRecord] = []
        self._closed = False
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        # final fix wave: emit 会被后端流线程 (streaming/mit 的 fault / safety_mode 事件) 与控制线程并发调用,
        # 且可能与 close 竞争 -> 一把锁串行化 events.jsonl 的写 / 关 (RLock: close 内部还会 emit)
        self._lock = threading.RLock()
        self._tick = 0
        self.meta = {
            "tag": tag,
            "profile": snapshot,
            **git_info(),
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "start_time": datetime.now().isoformat(timespec="seconds"),
            "end_status": None,
        }
        if extra_meta:  # Plan 3 T6 (如 collect_mode); 不给 = meta.json 与旧版相同
            self.meta.update(extra_meta)
        self._write_meta()

    # --- context manager: 异常 => status=error ---
    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            self.close("ok")
        elif issubclass(et, KeyboardInterrupt):
            self.close("interrupted")
        else:
            self.close("error", repr(ev))
        return False

    def _write_meta(self) -> None:
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # --- EventSink ---
    def emit(self, ev: LoopEvent) -> None:
        """线程安全 (后端线程可调); close 之后静默丢弃。"""
        line = json.dumps(
            {"tick": ev.tick, "t": ev.t, "kind": ev.kind, "data": ev.data}, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            if self._events.closed:
                return
            self._events.write(line)
            self._events.flush()

    def _emit_kind(self, kind: str, data: dict) -> None:
        self.emit(LoopEvent(tick=self._tick, t=self.clock.now(), kind=kind, data=data))

    # --- TickLogger ---
    def log_tick(self, rec: TickRecord) -> None:
        self._tick = rec.tick
        self._ticks.append(rec)
        if self._frame_pending:  # 本拍第 1 步写的帧 (loop: add_frame 在 log_tick 之前)
            self._frame_ticks[-1] = int(rec.tick)
            self._frame_pending = False

    def add_frame(self, high_rgb: np.ndarray, wrist_rgb: np.ndarray) -> None:
        if self._video_dead or self._closed:
            return
        try:
            if wrist_rgb.shape[:2] != high_rgb.shape[:2]:
                wrist_rgb = cv2.resize(wrist_rgb, (high_rgb.shape[1], high_rgb.shape[0]))
            frame = cv2.cvtColor(np.hstack([high_rgb, wrist_rgb]), cv2.COLOR_RGB2BGR)
            if self._w is None:
                h, w = frame.shape[:2]
                wr = self._writer_factory(str(self.dir / "video.mp4"), self.fps, (w, h))
                if not wr.isOpened():
                    self._disable_video("cannot open writer")
                    return
                self._w = wr
                self._size = (w, h)
            elif (frame.shape[1], frame.shape[0]) != self._size:  # 尺寸不符 cv2 会静默丢帧
                src = (frame.shape[1], frame.shape[0])
                if src not in self._resized_shapes:  # 每种新尺寸报一次 (不每帧刷)
                    self._resized_shapes.add(src)
                    self._emit_kind("video_frame_resized", {
                        "from_shape": [src[1], src[0]], "to_shape": [self._size[1], self._size[0]],
                        "tick": (self._tick + 1) if self._ticks else 0, "frame_index": self.n_frames})
                frame = cv2.resize(frame, self._size)
                self.n_resized_frames += 1
            self._w.write(frame)
            self.n_frames += 1
            self._frame_ticks.append(-1)
            self._frame_pending = True
        except Exception as e:
            self._disable_video(repr(e))

    def _disable_video(self, reason: str) -> None:
        self._video_dead = True
        if self._w is not None:
            try:
                self._w.release()
            except Exception:
                pass
            self._w = None
        self._emit_kind("video_disabled", {"reason": reason})

    def close(self, status: str, error: str | None = None, extra: dict | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        # 11-20 上机: 收尾时再按一次 Ctrl+C -> KeyboardInterrupt 打断 np.savez (不是 Exception, 下面接不住) -> 整条 run
        # 没有 telemetry.npz, 导出 / 分析全废。收尾期间 (主线程) 把 SIGINT 推迟到写完再补抛。
        with _defer_sigint() as got:
            self._close(status, error, extra)
        if got:
            raise KeyboardInterrupt

    def _close(self, status: str, error: str | None, extra: dict | None) -> None:
        # 先 release mp4 (后面任何一步抛异常都不该让 mp4 没写完文件头)
        if self._w is not None:
            try:
                self._w.release()
            except Exception:
                pass
            self._w = None
        if self._frame_ticks:
            self._save_video_ticks()
        try:
            self._write_npz()
        except Exception as e:
            status, error = "error", f"telemetry write failed: {e!r}" + (f"; {error}" if error else "")
        finally:
            if extra:
                self.meta.update(extra)
            self.meta.update({
                "end_status": status, "error": error, "n_ticks": len(self._ticks),
                "n_video_frames": self.n_frames, "n_resized_frames": self.n_resized_frames,
                "end_time": datetime.now().isoformat(timespec="seconds"),
                "duration_s": self.clock.now() - self._t0,
            })
            self._write_meta()
            with self._lock:
                self._events.close()

    def _save_video_ticks(self) -> None:
        """原子写 video_ticks.npy (同目录临时文件 + os.replace): 崩在半途不会留下截断的 npy 冒充完整文件。"""
        path = self.dir / "video_ticks.npy"
        tmp = self.dir / "video_ticks.npy.tmp"
        try:
            with open(tmp, "wb") as f:
                np.save(f, np.asarray(self._frame_ticks, np.int64))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except Exception as e:
            print(f"[RunRecord WARN] video_ticks.npy 写失败: {e!r} (导出会退回按相机拍对齐)", file=sys.stderr,
                  flush=True)
            try:
                self._emit_kind("video_ticks_save_failed", {"error": repr(e)})
            except Exception:
                pass
            try:
                tmp.unlink()
            except OSError:
                pass

    def _write_npz(self) -> None:
        rs = self._ticks
        if not rs:
            np.savez(self.dir / "telemetry.npz", tick=np.zeros(0, np.int64))
            return
        D = max((len(r.model_action) for r in rs if r.model_action is not None), default=8)

        def pad(a):
            if a is None:
                return np.full(D, np.nan)
            a = np.asarray(a, np.float64)
            return np.pad(a, (0, D - len(a)), constant_values=np.nan)

        out = {
            "tick": np.array([r.tick for r in rs], np.int64),
            "t": np.array([r.t for r in rs], np.float64),
            "state_q": np.stack([np.asarray(r.state_q, np.float64) for r in rs]),
            "state_grip": np.array([_nan_or(r.state_grip) for r in rs], np.float64),
            "model_action": np.stack([pad(r.model_action) for r in rs]),
            "target_q": np.stack([np.asarray(r.target_q, np.float64) for r in rs]),
            "target_grip": np.array([_nan_or(r.target_grip) for r in rs], np.float64),
            "safe_q": np.stack([np.asarray(r.safe_q, np.float64) for r in rs]),
            "safe_grip": np.array([_nan_or(r.safe_grip) for r in rs], np.float64),
            "chunk_id": np.array([r.chunk_id for r in rs], np.int64),
            "chunk_index": np.array([r.chunk_index for r in rs], np.int64),
            "infer_ms": np.array([r.infer_ms for r in rs], np.float64),
            "loop_dt": np.array([r.loop_dt for r in rs], np.float64),
        }
        for c in _STR_COLS:
            out[c] = np.array([getattr(r, c) for r in rs], dtype="U16")
        out["safety_changes"] = np.array(["|".join(r.safety_changes) for r in rs], dtype=str)
        out.update(_stamp_cols(rs))
        out.update(_extra_cols(rs))
        np.savez(self.dir / "telemetry.npz", **out)
