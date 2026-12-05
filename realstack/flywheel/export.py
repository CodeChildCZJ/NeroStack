"""rollout 导出: RunRecord 目录 -> 训练数据集 (LeRobot 16 维 / AgileX raw 8 维) + 每帧侧车 + episode 结果 + manifest。

对标: HG-DAgger (Kelly et al. 2019) 只聚合人工接管段 (segments="teleop"); π*0.6 RECAP 用整条 rollout +
      episode 成败标注 + 接管帧强制正优势 (segments="all" + run_outcome + 侧车 source 列); LeRobot `lerobot-record`
      的数据集格式 / AgileX 官方 raw 格式 (写盘器复用 realstack.collect.writers, 与采集逐字段同格式);
      b2_ref 的 next_qpos 约定 (follower_t1)。
差异:
  * 输入是 RunRecord (meta.json / telemetry.npz / video.mp4 / video_ticks.npy / 可选 outcome.json), 不是采集 episode。
  * 动作约定 (convention) 三选一, 写进每 episode 的 action_label:
      - leader_t    -> "leader_raw":     主臂原始读数 extra_leader_q / extra_leader_grip (夹爪**未乘**
                                         teleop.leader_gripper_scale, = 采集标签 P3-R3)。缺列 -> ConfigError (提示改用
                                         commanded_t 或 follower_t1)。**只对 source==teleop 拍有效 (ruling P3-R4)**:
                                         policy / blend / hold 拍上主臂是闲置读数, 不是标签 -> segments=all + leader_t
                                         直接 ConfigError (提示 --segments teleop 或 --convention commanded_t)。
      - follower_t1 -> "follower_next":  下一拍从臂实测 state_q[t+1] / state_grip[t+1]; t+1 必须在同一段内
                                         (不跨段边界 / 缺图拍), 所以每段丢最后一帧 (= b2_ref 每集少一帧的签名)。
                                         segments=teleop 时 HOLD 是段边界; segments=all 时 HOLD / starved 拍留在段内,
                                         标签会跨过它们 (用侧车 safety_mode == RUNNING 过滤)。
      - commanded_t -> "commanded_safe": 实际下发 safe_q / safe_grip (安全链之后; 策略段与接管段都有;
                                         接管段夹爪 = clip(scale x 主臂), 不是 extra_leader_*)。
    state 一律 = 本拍从臂实测 state_q / state_grip (copycat 修复: state 夹爪绝不取标签)。
  * segments (ruling P3-R4 的 episode 语义):
      - "teleop" -> segment_kind "intervention": 只导出 source == "teleop" 且 safety_mode == RUNNING 的拍; blend 拍
                  排除 (混合期间从臂跟的是插值目标, 同 T6 录帧闸门); 每个**最长连续**片段一个 episode。
                  写盘器 end() 的 outcome = "intervention" (人工纠正段本身不继承 run 的成败); run 结果另记
                  run_outcome / run_failure_type。帧数 < min_segment_frames (默认 10) 的片段不导出, 记入
                  manifest.skipped_segments。
      - "all"    -> segment_kind "rollout": 整条 run (policy / blend / teleop / hold / starved 拍都在 —— HOLD/starved
                  拍从臂确实被保持在那里, 是真实轨迹; 要滤掉用侧车 safety_mode / source 列)。**FAULT 拍默认排除**
                  (include_fault=True / --include-fault 保留; commanded_t 下 FAULT 拍 safe 为 NaN 照样剔除)。
                  不可导出的拍会把 run 拆成多段: 每段带 part_index / n_parts / is_run_tail; 只有尾段
                  segment_terminal=true 且 outcome = run 结果, 非尾段 outcome = "non_terminal" (终局结果不属于它)。
                  all 模式**不套** min_segment_frames (rollout 的碎片也是 run 的一部分, 丢了会让 RECAP 价值估计偏)。
                  尾段写盘时整段被拒 (每帧 FrameRejected -> EmptyEpisodeError): 不把终局结果挪给前一段 (那段并不以
                  run 结束收尾), 而是在 manifest.inputs[].tail_dropped=true 标出, 该 run 没有 segment_terminal 的 episode。
                  帧级接管标记 = 侧车 source 列 (teleop / blend 帧 = 人工纠正, RECAP 对这些帧强制正优势)。
    不可导出的拍 (无视频帧 / state 或标签非有限 / agilex 下 t<=0 / all 模式 FAULT) 都是段边界, 按原因计入
    manifest 的 dropped_ticks。
  * 图像: RunRecord 的 video.mp4 (mp4v 有损, 左 high 右 wrist, BGR) 解码后按列对半拆, 每路 resize 到写盘器的
    cam_h x cam_w (默认 480x640; 真机 1280x480 拆开就是 640x480, 不缩放)。manifest 记 image_source。
    tick -> 视频帧 (每 run 的计数都进 manifest.inputs[].video):
      - 先要求 meta.n_video_frames == 实际可解码帧数 (逐帧 grab 计数), 否则 ContractError (中途丢帧 / 截断)。
      - 有 video_ticks.npy (T7 fix 后的 RunRecord): 逐帧 tick 精确对应; 末尾 -1 帧 (写帧后没记 tick) 只在
        end_status ∈ {interrupted, error} 且只 1 帧时丢弃并记录, 其它情况 ContractError。
      - 没有 (旧 RunRecord): RunRecord 只在快照**同时有 high 与 wrist** 时写帧 (第 1 步, 先于第 6 步记 tick; HOLD/FAULT
        拍照写), 视频坏了 (events 里 video_disabled) 之后不再写 -> 帧 k = 第 k 个两路相机都在的拍 (seq_cam_* >= 0;
        无 seq 列 = 每拍)。要求 帧数 == 相机拍数; 中断/出错 run 允许多 1 帧 (末帧丢弃); 有 video_disabled 允许帧数 <
        相机拍数 (前缀); 其余 ContractError (写明 run 与各计数), 不猜。
  * outcome.json (eval.session 写的 2b 格式: outcome / failure_type / position / eval_session / trial); 缺 -> "unknown"。
  * 输出目录必须不存在或为空; 不支持 --append (manifest 描述一次导出; 合并交给 LeRobot 工具或重新整批导出)。
    --runs 按解析后的路径去重 (manifest 记被去掉的)。所有输入先全量校验 (缺列 / fps 不一 / 非整数 hz / 视频对不上)
    再建写盘器, 校验失败不留下半个数据集。manifest.json 最后写: 没有 manifest 的输出目录 = 导出中途失败, 不要用。
  * lerobot16 的 fps = control.hz, 必须是整数 (非整数 -> ConfigError, 不静默取整); timestamp = frame_index / fps
    (写盘器同采集); 真机控制环实际节拍有抖动, 原始 tick 与 t 在侧车里。
  * policy.action_hz 解耦 (meta.profile.policy.action_hz 存在且 != control.hz, 如 100 Hz 控制环 / 30 Hz 动作):
    数据集 fps = action_hz (lerobot16 同样要求整数)。先照常做 tick -> 视频帧映射 (video_ticks.npy 严格校验), 再
    resample_rows: 在**有视频帧的拍**上按 t 列走 core.clock.grid_due(1/action_hz) 网格, 每个网格时刻取第一个不早于它的
    拍, 迟到 >= 1 周期不补拍从该拍重起算 (= ControlLoop 录像闸门同一规则, 闸门录的帧全部选中)。之后整套逻辑 (分段 /
    三种约定 / 侧车) 在重采样后的行上原样执行: commanded_t / leader_t = 该拍的值; follower_t1 = **下一个重采样行**
    (≈ 1/action_hz 之后) 的从臂实测 (= 数据集帧率下的 next_qpos); 段边界 / 剔除计数都按行计。行不插值, 图像与
    state / 标签取同一真实控制拍。manifest.inputs[].video.resample 记录各计数。默认 (未给 action_hz) 完全不走这段。
  * 依赖: collect (写盘器 / CollectFrame / 异常) 与 eval (FAILURE_TYPES, outcome 合法值); 不 import apps / hw。
    cv2 / pandas 只在导出时 lazy import。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

from realstack.collect.base import CollectFrame, EmptyEpisodeError, FrameRejected, writer_registry
from realstack.core.clock import grid_due
from realstack.core.errors import ConfigError, ContractError
from realstack.core.types import ArmState
from realstack.eval.session import FAILURE_TYPES

EXPORTER_VERSION = "2"
IMAGE_SOURCE = "run_video_mp4v"
SIDECAR_PARQUET = "realstack_sidecar.parquet"
EPISODES_JSON = "realstack_episodes.json"
MANIFEST = "manifest.json"

FORMATS = ("lerobot16", "agilex_raw8")
CONVENTIONS = ("leader_t", "follower_t1", "commanded_t")
SEGMENTS = ("all", "teleop")
ACTION_LABELS = {"leader_t": "leader_raw", "follower_t1": "follower_next", "commanded_t": "commanded_safe"}
SEGMENT_KINDS = {"teleop": "intervention", "all": "rollout"}
OUTCOME_KEYS = ("outcome", "failure_type", "position", "eval_session", "trial")
INTERVENTION_OUTCOME = "intervention"
NON_TERMINAL_OUTCOME = "non_terminal"
_CRASH_STATUSES = ("interrupted", "error")

Fmt = Literal["lerobot16", "agilex_raw8"]
Convention = Literal["leader_t", "follower_t1", "commanded_t"]
Segments = Literal["all", "teleop"]


# =========================================================================== 读 run
@dataclass
class RunInput:
    dir: Path
    meta: dict
    tel: dict
    outcome: dict
    frame_of_tick: np.ndarray     # (T,) 视频帧号, -1 = 本拍无帧
    n_video_frames: int
    fps: float
    video: dict = field(default_factory=dict)   # 视频对齐计数 (进 manifest)

    @property
    def n_ticks(self) -> int:
        return int(len(self.tel["tick"]))


def read_outcome(run_dir: Path) -> dict:
    """outcome.json (2b 格式) -> 5 键 dict; 缺文件 -> outcome "unknown", 其余 None (不猜)。"""
    p = Path(run_dir) / "outcome.json"
    if not p.is_file():
        return {"outcome": "unknown", "failure_type": None, "position": None, "eval_session": None, "trial": None}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise ContractError(f"{p}: outcome.json 读不了 ({e!r}); 修好或删掉 (删掉 = unknown)") from e
    out = {k: d.get(k) for k in OUTCOME_KEYS}
    if out["outcome"] != "success" and out["outcome"] not in FAILURE_TYPES:
        raise ContractError(f"{p}: outcome={out['outcome']!r} 不是 success 或 {FAILURE_TYPES}")
    return out


def frame_map(tel: dict, n_file: int, n_meta: int | None, end_status: str | None = None,
              video_disabled: bool = False, video_ticks: np.ndarray | None = None,
              name: str = "run") -> tuple[np.ndarray, dict]:
    """tick 下标 -> 视频帧号 (-1 = 无帧) + 计数信息。规则见模块 docstring; 对不上 -> ContractError (写明各计数)。"""
    T = int(len(tel["tick"]))
    out = np.full(T, -1, np.int64)
    if "seq_cam_high" in tel and "seq_cam_wrist" in tel:
        cam = np.flatnonzero((np.asarray(tel["seq_cam_high"]) >= 0) & (np.asarray(tel["seq_cam_wrist"]) >= 0))
    else:
        cam = np.arange(T)
    info = {"n_meta_video_frames": n_meta, "n_file_frames": int(n_file), "n_camera_ticks": int(len(cam)),
            "video_disabled": bool(video_disabled), "end_status": end_status, "trailing_frame_dropped": 0}

    def bad(why: str):
        return ContractError(f"{name}: {why} (meta.n_video_frames={n_meta}, 文件可解码帧={n_file}, "
                             f"相机拍数={len(cam)}, 拍数={T}, end_status={end_status}, video_disabled={video_disabled})")

    n = int(n_file)
    if n_meta is not None and int(n_meta) != n:
        # 11-20 上机: Ctrl+C 落在 "mp4 写帧" 与 "帧计数 +1" 之间 -> 文件比 meta 多 1 帧 (该帧没有 tick)。只在中断收尾时容忍
        # 恰好多 1 帧, 按 meta 计数对齐、丢掉末帧; 其余不符照旧报错。
        if end_status in _CRASH_STATUSES and n == int(n_meta) + 1:
            n = int(n_meta)
            info["extra_trailing_file_frame"] = 1
        else:
            raise bad("meta 记录的视频帧数与文件实际帧数不符 (中途丢帧 / 截断), 无法对齐 tick 与视频帧")
    if video_ticks is not None:
        vt = np.asarray(video_ticks, np.int64)
        info["mapping"] = "video_ticks"
        if len(vt) != n:
            raise bad(f"video_ticks.npy 有 {len(vt)} 项 != 视频帧数")
        k = n
        while k > 0 and vt[k - 1] < 0:
            k -= 1
        trailing = n - k
        if trailing and not (trailing == 1 and end_status in _CRASH_STATUSES):
            raise bad(f"video_ticks 末尾有 {trailing} 个未记 tick 的帧")
        if (vt[:k] < 0).any():
            raise bad("video_ticks 中间有未记 tick 的帧")
        pos = {int(t): i for i, t in enumerate(np.asarray(tel["tick"]).tolist())}
        for f, t in enumerate(vt[:k].tolist()):
            if t not in pos or out[pos[t]] >= 0:
                raise bad(f"video_ticks 第 {f} 帧的 tick {t} 不在遥测里或重复")
            out[pos[t]] = f
        if not np.isin(np.flatnonzero(out >= 0), cam).all():
            raise bad("video_ticks 指向没有两路相机的拍")
        info.update(trailing_frame_dropped=trailing, n_mapped=k)
        return out, info
    info["mapping"] = "camera_seq" if len(cam) != T or "seq_cam_high" in tel else "identity"
    if n == len(cam):
        k = n
    elif n == len(cam) + 1 and end_status in _CRASH_STATUSES:
        k = len(cam)  # 第 1 步写了帧, 第 6 步记 tick 前中断 -> 末帧无 tick
        info["trailing_frame_dropped"] = 1
    elif video_disabled and n < len(cam):
        k = n
    else:
        raise bad("视频帧数与写过帧的拍数对不上")
    out[cam[:k]] = np.arange(k)
    info["n_mapped"] = int(k)
    return out, info


def count_video_frames(path: Path) -> int:
    """逐帧 grab 计数 (CAP_PROP_FRAME_COUNT 对 mp4v 只是容器估计)。"""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0
        n = 0
        while cap.grab():
            n += 1
        return n
    finally:
        cap.release()


def _has_event(run_dir: Path, kind: str) -> bool:
    p = run_dir / "events.jsonl"
    if not p.is_file():
        return False
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line).get("kind") == kind:
                return True
        except Exception:
            continue
    return False


def load_run_input(run_dir: Path, convention: str) -> RunInput:
    d = Path(run_dir)
    for f in ("meta.json", "telemetry.npz"):
        if not (d / f).is_file():
            raise ConfigError(f"{d}: 缺 {f}, 不是 RunRecord 目录")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    with np.load(d / "telemetry.npz", allow_pickle=False) as z:
        tel = {k: np.asarray(z[k]) for k in z.files}
    if len(tel.get("tick", [])) == 0:
        raise ConfigError(f"{d}: telemetry.npz 无逐拍数据")
    if convention == "leader_t" and ("extra_leader_q" not in tel or "extra_leader_grip" not in tel):
        raise ConfigError(f"{d}: 约定 leader_t 需要主臂读数列 extra_leader_q / extra_leader_grip, 本 run 没有 "
                          "(旧运行 / 未启用 hardware.leader); 改用 --convention commanded_t (实际下发) 或 "
                          "follower_t1 (下一拍从臂实测)")
    video = d / "video.mp4"
    n_file = count_video_frames(video) if video.is_file() else 0
    if n_file <= 0:
        raise ConfigError(f"{d}: 没有可读的 video.mp4 (logging.video 关了?), 导出需要图像")
    vt_path = d / "video_ticks.npy"
    vt = None
    if vt_path.is_file():
        try:
            vt = np.load(vt_path, allow_pickle=False)
            if vt.ndim != 1 or not np.issubdtype(vt.dtype, np.integer):
                raise ValueError(f"shape={vt.shape} dtype={vt.dtype}")
        except Exception as e:
            raise ContractError(f"{d}: video_ticks.npy 损坏或不完整 ({e!r}); 删掉它可退回按相机拍对齐 "
                                "(更严格, 对不上会报错)") from e
    n_meta = meta.get("n_video_frames")
    fot, info = frame_map(tel, n_file, None if n_meta is None else int(n_meta), meta.get("end_status"),
                          _has_event(d, "video_disabled"), vt, name=str(d))
    prof = meta.get("profile") or {}
    hz = (prof.get("control") or {}).get("hz")
    if hz is None:
        raise ConfigError(f"{d}: meta.profile.control.hz 缺失, 定不了数据集 fps")
    ahz = (prof.get("policy") or {}).get("action_hz")
    if ahz is not None and abs(float(ahz) - float(hz)) > 1e-9 * float(hz):  # 控制环与动作频率解耦: 重采样
        rows = resample_rows(np.asarray(tel["t"], np.float64), fot, float(ahz))
        if len(rows) == 0:
            raise ConfigError(f"{d}: 按 action_hz={ahz} 重采样后没有带视频帧的拍")
        info = dict(info, resample={"control_hz": float(hz), "action_hz": float(ahz), "n_ticks_raw": int(len(fot)),
                                    "n_candidate_ticks": int((fot >= 0).sum()), "n_rows": int(len(rows)),
                                    "rule": "grid_due(t, 1/action_hz) over ticks with a video frame"})
        tel = {k: v[rows] if v.ndim >= 1 and len(v) == len(fot) else v for k, v in tel.items()}
        fot = fot[rows]
        hz = ahz
    return RunInput(dir=d, meta=meta, tel=tel, outcome=read_outcome(d), frame_of_tick=fot,
                    n_video_frames=n_file, fps=float(hz), video=info)


def resample_rows(t: np.ndarray, frame_of_tick: np.ndarray, action_hz: float) -> np.ndarray:
    """控制拍遥测 -> action_hz 时间轴的行下标 (升序)。只在有视频帧的拍里选; 按 t 列 (= 拍起点) 走 core.clock.grid_due
    网格: 每个网格时刻取**第一个不早于它** (容差 GRID_EPS_S) 的带帧拍; 迟到 >= 1 个周期 (卡顿 / 同步推理阻塞) 不补拍,
    从该拍重起算 —— 与 ControlLoop 录像闸门同一规则, 所以闸门录的帧会被全部选中 (控制环每拍都录帧时就是按网格抽拍)。
    行与行之间不插值: 图像 / state / 标签都取同一个真实控制拍的值 (严格对齐视频帧)。"""
    period = 1.0 / float(action_hz)
    out, nxt = [], None
    for i in np.flatnonzero(np.asarray(frame_of_tick) >= 0).tolist():
        due, n2 = grid_due(nxt, float(t[i]), period)
        if due:
            out.append(i)
            nxt = n2
    return np.asarray(out, np.int64)


class _VideoReader:
    """顺序解码 RunRecord 视频 (只前进, 不常驻整段); get(k) -> (high_rgb, wrist_rgb) 已 resize 到 (h, w)。"""

    def __init__(self, path: Path, cam_h: int, cam_w: int):
        import cv2
        self._cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ContractError(f"打不开视频 {path}")
        self.path, self.h, self.w = path, int(cam_h), int(cam_w)
        self.pos = -1
        self._cur = None

    def get(self, k: int):
        if k < self.pos:
            raise ContractError(f"{self.path}: 视频只能顺序读 (要第 {k} 帧, 已到 {self.pos})")
        while self.pos < k:
            ok, frame = self.cap.read()
            if not ok:
                raise ContractError(f"{self.path}: 解码到第 {self.pos + 1} 帧失败 (需要第 {k} 帧), 视频截断?")
            self.pos += 1
            self._cur = frame
        cv2 = self._cv2
        rgb = cv2.cvtColor(self._cur, cv2.COLOR_BGR2RGB)
        half = rgb.shape[1] // 2
        out = []
        for part in (rgb[:, :half], rgb[:, half:2 * half]):  # 左 high, 右 wrist
            if part.shape[:2] != (self.h, self.w):
                part = cv2.resize(part, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            out.append(np.ascontiguousarray(part))
        return out[0], out[1]

    def close(self):
        self.cap.release()


# =========================================================================== 分段
@dataclass
class Segment:
    ticks: np.ndarray            # 导出帧对应的拍下标 (连续)
    label_rows: np.ndarray       # 标签取哪一拍 (follower_t1 = ticks + 1, 其余 = ticks)


@dataclass
class RunPlan:
    run: RunInput
    segments: list[Segment] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    dropped: dict = field(default_factory=dict)
    tail_dropped: bool = False   # 尾段写盘时整段被拒 (EmptyEpisodeError): 没有任何导出 episode 带终局结果


def _labels(tel: dict, convention: str) -> tuple[np.ndarray, np.ndarray]:
    """(T,7) q, (T,) grip —— 以"拍"为行的标签源 (follower_t1 的错位在分段时做)。"""
    if convention == "leader_t":
        return np.asarray(tel["extra_leader_q"], np.float64), np.asarray(tel["extra_leader_grip"], np.float64)
    if convention == "follower_t1":
        return np.asarray(tel["state_q"], np.float64)[:, :7], np.asarray(tel["state_grip"], np.float64)
    return np.asarray(tel["safe_q"], np.float64)[:, :7], np.asarray(tel["safe_grip"], np.float64)


def _runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """mask 里所有最长 True 连续段 [a, b) (按拍号)。"""
    out, a = [], None
    for i, v in enumerate(mask.tolist() + [False]):
        if v and a is None:
            a = i
        elif not v and a is not None:
            out.append((a, i))
            a = None
    return out


def discard_ticks(run_dir: Path) -> list[int]:
    """events.jsonl 里操作员按 z (action discard_last) 的拍号, 按时间顺序; 没文件 / 坏行 -> 忽略。"""
    p = Path(run_dir) / "events.jsonl"
    out = []
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("kind") == "intervention" and (e.get("data") or {}).get("action") == "discard_last":
            out.append(int(e.get("tick", -1)))
    return out


def apply_discards(starts: list[int], ticks: list[int]) -> set[int]:
    """每次撤销丢"已开始 (起点 <= 按键拍) 且还没丢的段里最晚开始的那段" = 接管中按丢当前段, 交还后按丢刚才那段;
    连按 n 次往前丢 n 段。返回被丢段的下标。"""
    gone: set[int] = set()
    for d in ticks:
        cand = [i for i, s in enumerate(starts) if s <= d and i not in gone]
        if cand:
            gone.add(max(cand, key=lambda i: starts[i]))
    return gone


def plan_run(run: RunInput, convention: str, segments: str, fmt: str, min_segment_frames: int,
             include_fault: bool = False, discards: list[int] | None = None) -> RunPlan:
    tel = run.tel
    T = run.n_ticks
    source = np.asarray(tel.get("source", np.array(["policy"] * T))).astype(str)
    mode = np.asarray(tel.get("safety_mode", np.array(["RUNNING"] * T))).astype(str)
    plan = RunPlan(run=run)
    if segments == "teleop":
        ok = (source == "teleop") & (mode == "RUNNING")
        checks = {}
    else:
        ok = np.ones(T, bool)
        checks = {} if include_fault else {"fault": mode != "FAULT"}
    sq = np.asarray(tel["state_q"], np.float64)[:, :7]
    sg = np.asarray(tel["state_grip"], np.float64)
    lq, lg = _labels(tel, convention)
    checks.update({
        "no_video": run.frame_of_tick >= 0,
        "nonfinite_state": np.isfinite(sq).all(axis=1) & np.isfinite(sg),
        "nonfinite_label": np.isfinite(lq).all(axis=1) & np.isfinite(lg),
    })
    if fmt == "agilex_raw8":  # 写盘器按 ts<=0 静默跳过该流, 这里显式剔除并计数
        checks["nonpositive_ts"] = np.asarray(tel["t"], np.float64) > 0
    for reason, good in checks.items():
        bad = ok & ~good
        if bad.any():
            plan.dropped[reason] = int(bad.sum())
        ok &= good
    min_frames = max(1, int(min_segment_frames)) if segments == "teleop" else 1  # all 模式不套最小帧数
    for a, b in _runs_of(ok):
        ticks = np.arange(a, b)
        rows = ticks
        if convention == "follower_t1":  # 标签 = 同段内下一拍从臂; 段末一帧没有同段的下一拍 -> 丢
            ticks, rows = ticks[:-1], ticks[1:]
        n = len(ticks)
        if n < min_frames:
            reason = (f"shorter_than_min_segment_frames({min_segment_frames})" if segments == "teleop"
                      else "empty_after_follower_t1_drop")
            plan.skipped.append({"run_dir": str(run.dir), "tick_start": int(tel["tick"][a]),
                                 "tick_end": int(tel["tick"][b - 1]), "frames": int(n), "reason": reason})
            continue
        plan.segments.append(Segment(ticks=ticks, label_rows=rows))
    if segments == "teleop":  # 11-22 DAgger 撤销键 z: 只作用于接管段 (all 模式是整条 rollout, 不按段撤)
        d = discard_ticks(run.dir) if discards is None else list(discards)
        all_starts = [int(tel["tick"][a]) for a, _ in _runs_of(ok)]  # 含太短被跳的段: 撤销按到短段上不误伤前一段
        gone_starts = {all_starts[i] for i in apply_discards(all_starts, d)}
        gone = {i for i, s in enumerate(plan.segments) if int(tel["tick"][s.ticks[0]]) in gone_starts}
        for i in sorted(gone):
            s = plan.segments[i]
            plan.skipped.append({"run_dir": str(run.dir), "tick_start": int(tel["tick"][s.ticks[0]]),
                                 "tick_end": int(tel["tick"][s.ticks[-1]]), "frames": int(len(s.ticks)),
                                 "reason": "operator_discarded"})
        plan.segments = [s for i, s in enumerate(plan.segments) if i not in gone]
    return plan


# =========================================================================== 导出
def _profile_summary(meta: dict) -> dict:
    prof = meta.get("profile") or {}
    pol = prof.get("policy") or {}
    blob = json.dumps(prof, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return {"name": prof.get("name"), "sha256": hashlib.sha256(blob).hexdigest(),
            "policy": {"host": pol.get("host"), "port": pol.get("port"), "contract": pol.get("contract")},
            "control_hz": (prof.get("control") or {}).get("hz")}


def _check_out_dir(out_dir: Path) -> None:
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ConfigError(f"输出目录 {out_dir} 已存在且非空; 导出只写全新目录 (不支持追加, 换个 --out)")


def _make_writer(fmt: str, out_dir: Path, task: str, fps: float, cam_h: int, cam_w: int,
                 grip_open_mm, grip_closed_mm):
    import realstack.collect.writers  # noqa: F401  注册 lerobot16 / agilex_raw8
    if fmt == "lerobot16":
        return writer_registry.create("lerobot16", dataset_dir=out_dir, task=task, fps=int(fps),
                                      cam_h=cam_h, cam_w=cam_w)
    return writer_registry.create("agilex_raw8", out_dir=out_dir, start_index=0,
                                  grip_open_mm=grip_open_mm, grip_closed_mm=grip_closed_mm)


def _dedup(run_dirs) -> tuple[list[Path], list[str]]:
    seen, out, dups = set(), [], []
    for r in run_dirs:
        key = str(Path(r).resolve()).lower()
        if key in seen:
            dups.append(str(r))
            continue
        seen.add(key)
        out.append(Path(r))
    return out, dups


def _episode_outcome(segments: str, is_tail: bool, run_outcome: str) -> tuple[str, bool]:
    """(写盘器 end() 的 outcome, segment_terminal) —— ruling P3-R4。"""
    if segments == "teleop":
        return INTERVENTION_OUTCOME, False
    return (run_outcome, True) if is_tail else (NON_TERMINAL_OUTCOME, False)


def export_runs(run_dirs: list[Path], out_dir: Path, fmt: Fmt, convention: Convention, segments: Segments,
                task: str, *, min_segment_frames: int = 10, cam_h: int = 480, cam_w: int = 640,
                grip_open_mm: float | None = None, grip_closed_mm: float | None = None,
                include_fault: bool = False) -> Path:
    """导出若干 RunRecord 目录到全新 out_dir; 返回 manifest.json 路径。见模块 docstring。"""
    if fmt not in FORMATS:
        raise ConfigError(f"format 必须是 {FORMATS}, 得到 {fmt!r}")
    if convention not in CONVENTIONS:
        raise ConfigError(f"convention 必须是 {CONVENTIONS}, 得到 {convention!r}")
    if segments not in SEGMENTS:
        raise ConfigError(f"segments 必须是 {SEGMENTS}, 得到 {segments!r}")
    if convention == "leader_t" and segments == "all":  # ruling P3-R4
        raise ConfigError("leader_t (主臂读数) 只在接管拍 (source==teleop) 上是标签; policy / blend / hold 拍上主臂是"
                          "闲置读数。用 --segments teleop, 或整条 rollout 改用 --convention commanded_t (或 follower_t1)")
    run_dirs, dups = _dedup(run_dirs)
    if not run_dirs:
        raise ConfigError("至少给一个 run 目录")
    out_dir = Path(out_dir)
    _check_out_dir(out_dir)
    # ---- 1. 全量校验 + 分段 (不碰 out_dir) ----
    runs = [load_run_input(Path(r), convention) for r in run_dirs]
    fps_set = {r.fps for r in runs}
    if len(fps_set) != 1:
        raise ConfigError(f"各 run 的数据集 fps (control.hz, 解耦时 policy.action_hz) 不一致 {sorted(fps_set)}, "
                          "一个数据集只能一个 fps; 分批导出")
    fps = fps_set.pop()
    if fmt == "lerobot16" and not float(fps).is_integer():
        raise ConfigError(f"control.hz={fps} 不是整数, lerobot16 的 fps 必须是整数 (不静默取整)")
    plans = [plan_run(r, convention, segments, fmt, min_segment_frames, include_fault) for r in runs]
    if not any(p.segments for p in plans):
        raise ConfigError(f"没有可导出的片段 (segments={segments}, min_segment_frames={min_segment_frames}); "
                          f"跳过: {[s for p in plans for s in p.skipped]} 剔除拍: {[p.dropped for p in plans]}")
    # ---- 2. 写 ----
    label = ACTION_LABELS[convention]
    kind = SEGMENT_KINDS[segments]
    writer = _make_writer(fmt, out_dir, task, fps, cam_h, cam_w, grip_open_mm, grip_closed_mm)
    side_rows: list[dict] = []
    episodes: list[dict] = []
    rejected: dict[str, int] = {}
    empty_segments: list[dict] = []
    ep_idx = 0
    try:
        for plan in plans:
            run, tel, meta = plan.run, plan.run.tel, plan.run.meta
            sq = np.asarray(tel["state_q"], np.float64)[:, :7]
            sg = np.asarray(tel["state_grip"], np.float64)
            lq, lg = _labels(tel, convention)
            source = np.asarray(tel["source"]).astype(str) if "source" in tel else np.array(["policy"] * run.n_ticks)
            mode = (np.asarray(tel["safety_mode"]).astype(str) if "safety_mode" in tel
                    else np.array(["RUNNING"] * run.n_ticks))
            t_col = np.asarray(tel["t"], np.float64)
            stamp_h = np.asarray(tel["stamp_cam_high"], np.float64) if "stamp_cam_high" in tel else t_col
            stamp_w = np.asarray(tel["stamp_cam_wrist"], np.float64) if "stamp_cam_wrist" in tel else t_col
            psum = _profile_summary(meta)
            n_parts = len(plan.segments)
            reader = _VideoReader(run.dir / "video.mp4", cam_h, cam_w)
            try:
                for part, seg in enumerate(plan.segments):
                    is_tail = part == n_parts - 1
                    outcome, terminal = _episode_outcome(segments, is_tail, run.outcome["outcome"])
                    ep_meta = {
                        "run_dir": str(run.dir), "run_tag": meta.get("tag"),
                        "tick_start": int(tel["tick"][seg.ticks[0]]), "tick_end": int(tel["tick"][seg.ticks[-1]]),
                        "segment_kind": kind, "outcome": outcome, "segment_terminal": terminal,
                        "run_outcome": run.outcome["outcome"], "run_failure_type": run.outcome["failure_type"],
                        "position": run.outcome["position"], "eval_session": run.outcome["eval_session"],
                        "trial": run.outcome["trial"],
                        "part_index": part, "n_parts": n_parts, "is_run_tail": is_tail,
                        "segments": segments, "convention": convention, "action_label": label,
                        "collect_mode": meta.get("collect_mode"),
                        "leader_gripper_scale": meta.get("leader_gripper_scale"),
                        "profile": psum["name"], "policy": psum["policy"], "ckpt": None,
                        "git_hash": meta.get("git_hash"),
                    }
                    writer.begin(dict(ep_meta))
                    rows, fi = [], 0
                    for t_i, r_i in zip(seg.ticks.tolist(), seg.label_rows.tolist()):
                        hi, wr = reader.get(int(run.frame_of_tick[t_i]))
                        fr = CollectFrame(
                            t=float(t_col[t_i]),
                            follower=ArmState(q=sq[t_i].copy(), gripper=float(sg[t_i]), status={}),
                            leader=ArmState(q=lq[r_i].copy(), gripper=float(lg[r_i]), status={}),
                            high_rgb=hi, wrist_rgb=wr,
                            stamps={"master": float(t_col[t_i]), "puppet": float(t_col[t_i]),
                                    "cam_high": float(stamp_h[t_i]) if np.isfinite(stamp_h[t_i]) else float(t_col[t_i]),
                                    "cam_wrist": float(stamp_w[t_i]) if np.isfinite(stamp_w[t_i]) else float(t_col[t_i])})
                        try:
                            writer.add(fr)
                        except FrameRejected as e:
                            rejected[e.reason] = rejected.get(e.reason, 0) + 1
                            continue
                        rows.append({"episode_index": ep_idx, "frame_index": fi, "run_dir": str(run.dir),
                                     "tick": int(tel["tick"][t_i]), "t": float(t_col[t_i]),
                                     "source": str(source[t_i]), "safety_mode": str(mode[t_i])})
                        fi += 1
                    src_counts = {}
                    for r in rows:
                        src_counts[r["source"]] = src_counts.get(r["source"], 0) + 1
                    try:
                        writer.end(outcome, {"num_frames_exported": fi, "source_counts": src_counts})
                    except EmptyEpisodeError:
                        if is_tail and segments == "all":
                            plan.tail_dropped = True
                        empty_segments.append({"run_dir": str(run.dir), "tick_start": ep_meta["tick_start"],
                                               "tick_end": ep_meta["tick_end"], "reason": "all_frames_rejected"})
                        continue
                    side_rows += rows
                    episodes.append({"episode_index": ep_idx, "num_frames": fi, "source_counts": src_counts,
                                     **ep_meta})
                    ep_idx += 1
            finally:
                reader.close()
        writer_info = writer.finalize()
    finally:
        close = getattr(writer, "close", None)
        if close is not None:
            close()
    # ---- 3. 侧车 + manifest ----
    import pandas as pd
    df = pd.DataFrame(side_rows, columns=["episode_index", "frame_index", "run_dir", "tick", "t", "source",
                                          "safety_mode"])
    df.to_parquet(out_dir / SIDECAR_PARQUET, index=False)
    (out_dir / EPISODES_JSON).write_text(json.dumps(episodes, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    dropped_total: dict[str, int] = {}
    for p in plans:
        for k, v in p.dropped.items():
            dropped_total[k] = dropped_total.get(k, 0) + v
    manifest = {
        "exporter": "realstack.flywheel.export", "exporter_version": EXPORTER_VERSION,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "image_source": IMAGE_SOURCE,
        "params": {"format": fmt, "convention": convention, "action_label": label, "segments": segments,
                   "segment_kind": kind, "task": task,
                   "min_segment_frames": int(min_segment_frames) if segments == "teleop" else None,
                   "include_fault": bool(include_fault), "fps": fps,
                   "cam_h": int(cam_h), "cam_w": int(cam_w), "grip_open_mm": grip_open_mm,
                   "grip_closed_mm": grip_closed_mm},
        "inputs": [{"run_dir": str(p.run.dir), "tag": p.run.meta.get("tag"),
                    "git_hash": p.run.meta.get("git_hash"), "git_clean": p.run.meta.get("git_clean"),
                    "start_time": p.run.meta.get("start_time"), "end_status": p.run.meta.get("end_status"),
                    "profile": _profile_summary(p.run.meta), "collect_mode": p.run.meta.get("collect_mode"),
                    "leader_gripper_scale": p.run.meta.get("leader_gripper_scale"),
                    "n_ticks": p.run.n_ticks, "n_video_frames": p.run.n_video_frames, "video": p.run.video,
                    "outcome": p.run.outcome, "episodes": sum(1 for e in episodes if e["run_dir"] == str(p.run.dir)),
                    "dropped_ticks": p.dropped, "tail_dropped": p.tail_dropped} for p in plans],
        "duplicate_runs_removed": dups,
        "output": {"dir": str(out_dir), "format": fmt, "episodes": len(episodes), "frames": len(side_rows),
                   "repo_id": f"local/{out_dir.name}" if fmt == "lerobot16" else None,
                   "sidecar": SIDECAR_PARQUET, "episodes_json": EPISODES_JSON, "writer_finalize": writer_info},
        "skipped_segments": [s for p in plans for s in p.skipped] + empty_segments,
        "dropped_ticks": dropped_total,
        "rejected_frames": rejected,
    }
    mp = out_dir / MANIFEST
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return mp
