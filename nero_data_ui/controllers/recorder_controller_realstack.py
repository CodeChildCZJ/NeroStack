"""realstack 录制控制器: 与旧 RecorderController 同构造参数 / 公开方法 / 信号, 内部换成 realstack 采集栈。

对标: nero_data_ui/controllers/recorder_controller.py::RecorderController (同一 UI 契约与 RecState 状态机:
     IDLE / RECORDING / PAUSED / SAVING / SAVE_FAILED; 后台 save / finalize QThread; SAVE_FAILED 可重试) +
     realstack/apps/collect.py::run_linkage (firmware_linkage 只读采集: EpisodeRecorder + LeRobotWriter + LinkageWatch)。
差异:
  * 录制节拍 = realstack EpisodeRecorder (同旧 _RecordThread 单拍规则, 另把跳过原因计数写进 episode 侧车);
    写盘 = realstack LeRobotWriter (lerobot16, 与旧 LeRobotRecorder 逐字段一致, 侧车 meta/realstack_episodes.jsonl)。
    episode meta 记 collect_mode=firmware_linkage / leader_gripper_scale=1.0 / action_label=leader_raw (ruling P3-R3)。
  * 录制中联动监视 (T6 LinkageWatch, firmware_linkage): 连续 15 帧 max|主−从| > 15° → 这些帧跳过
    "linkage_diverged" + 自动暂停 (auto_paused 信号, UI 弹三选项窗)。
  * 开录前联动检查 (fix round 1): IDLE → RECORDING 前读一次嗅探器缓存 (realstack.apps.collect.linkage_check n=1, 不阻塞;
    realstack collect 是 15 帧 0.5 s, 在 UI 主线程会卡): max|主−从| > collect.linkage_check_tol_deg (默认 5°) 或读不到 →
    拒绝开录, 提示文本同 T6。
  * 从臂夹爪守卫 (fix round 1, FollowerGripperGuard): 从臂夹爪读不到的帧拒收 "follower_gripper_missing" + 每条 episode
    首次告警事件 —— 不让 state 夹爪静默回退主臂 (copycat)。与 LinkageWatch 经 chain_frame_checks 串联。
  * save 结果:
      - 成功 → episode_saved + IDLE (= 旧);
      - EmptyEpisodeError (写盘器已自动丢弃) → IDLE + save_failed 文本说明 (旧: 0 帧 save 静默 no-op —— 0 帧守门照旧保留,
        这条只在 SAVE_FAILED 重试时写盘器已空等边角路径出现);
      - CommittedError (已落盘, 只侧车行写失败) → 按"已保存"处理: episode_saved + IDLE, 再经 info_message(标题, 文本)
        提示"已保存但侧车写失败, 数据完整, 不要重录" (LiveView 以 information 框显示, 不走"录制操作失败");
      - 其它 → SAVE_FAILED, 保留 episode, 可重试 save (LeRobotWriter 恢复 buffer) 或 discard (= 旧)。
  * 线程: EpisodeRecorder 的录制线程与 SDK 嗅探回调线程**从不碰 Qt**: 录制线程只写线程安全的事件队列 /
    LinkageWatch 的 Event; 主线程 100 ms QTimer (_poll) 取帧数 / 算实测 fps / 取暂停请求 / 排空事件后再 emit 信号。
    save / finalize 在 QThread 里跑, 结果经信号 (跨线程自动 queued) 回到主线程槽。
  * 帧数信号: 旧代码每帧 emit frame_count_changed; 这里 10 Hz 合并 emit (UI 只用它刷表头)。
  * 旧的 add_frame() (已废弃, 只给 hw=None 的单测) 在本后端为 no-op。dataset_fallback 信号保留但从不发 (= 旧, 已废弃)。
  * 需要 RealstackHardwareManager (用它跨重连稳定的 rs_cameras / rs_leader / rs_follower 与 clock)。
  * software_teleop (hw.collect_mode, 2026-11-10 起默认; = realstack collect run_software 的录制部分):
      - EpisodeRecorder 同 CLI: follower = hw.rs_follower (= follower_reader: arm.read + 夹爪读数), leader = 主臂,
        gate = hw.rs_gate (TeleopGate: 只录 RUNNING + teleop 拍, HOLD / 混合 / 循环停 -> not_teleop 跳过),
        frame_check = FollowerGripperGuard (无 LinkageWatch / 开录前联动检查: 不是固件联动);
      - 数据集 fps = hw.dataset_fps() (profile collect.fps, collect_software_fast = 30, 与 100 Hz 控制环解耦), 覆盖 UI fps;
      - meta: collect_mode=software_teleop / leader_gripper_scale = profile 值 / action_label=leader_raw (ruling P3-R3);
      - 开录前要求控制循环在跑且安全态 RUNNING; 录制中安全态离开 RUNNING (HOLD / FAULT) 或控制循环停 -> 自动暂停
        (auto_paused 三选项窗; 经过 HOLD 的 episode 建议丢弃, TUNING §6)。
  * _buffer.duration_s(): LiveView 表头读 (旧 EpisodeBuffer 接口), 这里 = 帧数 / fps。
"""
from __future__ import annotations

import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Callable, Optional

from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal

from nero_data_ui.controllers.recorder_controller import RecState
from realstack.collect.base import CommittedError, EmptyEpisodeError
from realstack.core.errors import ContractError

LINKAGE_PAUSE_REASON = "从臂没跟主臂 (linkage_diverged): 固件联动可能关着, 本条建议丢弃"
_SAY_KINDS = {"save_failed", "orphan_episodes", "writer_warning", "record_thread_stuck", "discard_incomplete",
              "begin_failed", "episode_saved_sidecar_failed", "write_error", "linkage_diverged", "collect_skip",
              "follower_gripper_missing"}


class _QueueSink:
    """EventSink: 录制线程 emit → deque (append/popleft 线程安全), 主线程 _poll 排空。"""

    def __init__(self, maxlen: int = 2000):
        self._q: deque = deque(maxlen=maxlen)

    def emit(self, ev) -> None:
        self._q.append(ev)

    def drain(self) -> list:
        out = []
        while True:
            try:
                out.append(self._q.popleft())
            except IndexError:
                return out


class _DurationView:
    """旧 EpisodeBuffer 的 duration_s() 接口 (LiveView 表头 "This ep: Xs" 读 recorder._buffer.duration_s())。"""

    def __init__(self, ctrl: "RealstackRecorderController"):
        self._ctrl = ctrl

    def duration_s(self) -> float:
        return self._ctrl.frame_count() / max(1, int(self._ctrl.fps))


class _SaveThread(QThread):
    succeeded = pyqtSignal(str)
    empty = pyqtSignal(str)
    committed = pyqtSignal(str, str)   # path, detail
    failed = pyqtSignal(str)

    def __init__(self, rec):
        super().__init__()
        self._rec = rec

    def run(self):
        try:
            path = self._rec.save("success")
            self.succeeded.emit(str(path))
        except EmptyEpisodeError as e:
            self.empty.emit(str(e))
        except CommittedError as e:
            self.committed.emit(str(e.path), str(e))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(repr(e))


class _FinalizeThread(QThread):
    succeeded = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, writer):
        super().__init__()
        self._writer = writer

    def run(self):
        try:
            self.succeeded.emit(dict(self._writer.finalize()))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(repr(e))


def _default_writer_factory(dataset_dir: Path, task: str, fps: int):
    import realstack.collect.writers  # noqa: F401  注册 lerobot16
    from realstack.collect.writers.lerobot import LeRobotWriter
    return LeRobotWriter(dataset_dir=dataset_dir, task=task, fps=fps)


class RealstackRecorderController(QObject):
    state_changed = pyqtSignal(object)              # RecState (= 旧 RecState 枚举, UI 直接比较)
    frame_count_changed = pyqtSignal(int)
    actual_fps_changed = pyqtSignal(float)
    episode_saved = pyqtSignal(str, int)            # path, ep_idx
    save_failed = pyqtSignal(str)
    low_fps_warning = pyqtSignal(float)
    cannot_start_in_failed_state = pyqtSignal()
    dataset_fallback = pyqtSignal(str, str)         # 保留 (= 旧, 不再发)
    cam_stalled = pyqtSignal(str)
    auto_paused = pyqtSignal(str)
    finalize_started = pyqtSignal()
    finalize_succeeded = pyqtSignal(dict)
    finalize_failed = pyqtSignal(str)
    fps_changed = pyqtSignal(int)
    info_message = pyqtSignal(str, str)             # 新增 (非失败提示): title, text

    POLL_MS = 100

    def __init__(self, hw, dataset_dir: Optional[Path], task: str, fps: int = 30, *,
                 writer_factory: Callable[[Path, str, int], object] | None = None,
                 linkage_watch_tol_deg: float = 15.0, linkage_watch_frames: int = 15,
                 linkage_check_tol_deg: float = 5.0):
        super().__init__()
        self.hw = hw
        _dd = Path(dataset_dir) if dataset_dir is not None else None
        if _dd is not None and not _dd.exists():
            print(f"[RealstackRecorderController.__init__] dataset_dir 不存在: {_dd},已重置为 None")
            _dd = None
        self.dataset_dir = _dd
        self.task = task
        self.fps = fps
        self._state = RecState.IDLE
        self._writer_factory = writer_factory or _default_writer_factory
        self._writer_factory_injected = writer_factory is not None   # 测试注入: 一律用它 (不按 profile 选格式)
        self._recorder = None        # LeRobotWriter (名字沿用旧 _recorder: Settings 据此判断 fps 是否已锁)
        self._rec = None             # realstack EpisodeRecorder
        self._sink = _QueueSink()
        self.events: deque = deque(maxlen=500)   # 已排空的录制事件 (诊断 / 测试)
        from realstack.apps.collect import FollowerGripperGuard, LinkageWatch
        self._watch = LinkageWatch(linkage_watch_tol_deg, linkage_watch_frames, sink=self._sink,
                                   clock=getattr(hw, "clock", None))
        self._grip_guard = FollowerGripperGuard(sink=self._sink, clock=getattr(hw, "clock", None))
        self.linkage_check_tol_deg = float(linkage_check_tol_deg)
        self._save_thread: Optional[_SaveThread] = None
        self._finalize_thread: Optional[_FinalizeThread] = None
        self._saving_ep_idx = -1
        self._last_save_ts: float = 0.0
        self._emitted_frames = 0
        self._fps_t0 = 0.0
        self._fps_n0 = 0
        self._low_fps_streak = 0
        self._buffer = _DurationView(self)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(self.POLL_MS)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start()

    # ------------------------------------------------------------------ 模式
    @property
    def collect_mode(self) -> str:
        return str(getattr(self.hw, "collect_mode", "firmware_linkage") or "firmware_linkage")

    @property
    def is_software_teleop(self) -> bool:
        return self.collect_mode == "software_teleop"

    def _sync_dataset_fps(self):
        """software_teleop: 数据集 fps 取 profile collect.fps (写盘器建之前才改; 已建则 fps 已锁)。"""
        if not self.is_software_teleop or self._recorder is not None:
            return
        fps = self.hw.dataset_fps() if hasattr(self.hw, "dataset_fps") else None
        if fps and int(fps) != int(self.fps):
            print(f"[RealstackRecorderController] software_teleop: 数据集 fps = profile collect.fps {fps} "
                  f"(覆盖 UI 设置 {self.fps})")
            self.fps = int(fps)
            self.fps_changed.emit(int(fps))

    @property
    def writer_name(self) -> str:
        """当前写盘格式: software_teleop 取 profile collect.writer (11-11 起默认 agilex_raw8 = B 格式);
        firmware_linkage 固定 lerobot16 (= 旧)。"""
        if self.is_software_teleop:
            try:
                prof = getattr(self.hw, "profile", None)
            except Exception:  # noqa: BLE001 — profile 加载失败: 按 A (旧行为), 建写盘器时会再报真实错误
                prof = None
            w = getattr(getattr(prof, "collect", None), "writer", None)
            if w:
                return str(w)
        return "lerobot16"

    def _new_writer(self):
        """建写盘器。B 格式 (agilex_raw8) 走 realstack build_writer (同 CLI: 接着已有 episode 编号, 夹爪按 profile);
        A 格式沿用 UI 工厂 (task / fps 取 UI)。software_teleop 下两者都先核对目录已有格式, 不让 A/B 混写。"""
        if self._writer_factory_injected:
            return self._writer_factory(self.dataset_dir, self.task, int(self.fps))
        if self.is_software_teleop:
            from realstack.apps.collect import build_writer, check_dataset_format
            if self.writer_name != "lerobot16":
                return build_writer(self.hw.profile, self.dataset_dir)
            check_dataset_format("lerobot16", self.dataset_dir)
        return self._writer_factory(self.dataset_dir, self.task, int(self.fps))

    def prepare_writer(self) -> Optional[str]:
        """连接前预开写盘器 (打开已有 dataset ~1 s, 持 GIL)。software_teleop 的 100 Hz 控制环一旦跑起来,
        首次按 SPACE 再开会抢 GIL → 主臂读数陈旧 → teleop_lost (2026-11-10 上机实测 177 ms)。
        -> None = 已就绪 / 不需要; 否则错误文本 (不阻止连接, 按 SPACE 时照旧报)。"""
        if self._state != RecState.IDLE or self._recorder is not None or self.dataset_dir is None:
            return None
        try:
            self._sync_dataset_fps()
            self._recorder = self._new_writer()
        except Exception as e:  # noqa: BLE001
            print(f"[RealstackRecorderController.prepare_writer] {e!r}")
            return repr(e)
        return None

    # ------------------------------------------------------------------ 懒建写盘器 / 节拍器
    def _ensure_recorder(self):
        if self._recorder is None:
            if self.dataset_dir is None:
                raise RuntimeError("dataset_dir 未设置,请先在 Live View 弹窗或 Settings 里指定输出目录")
            self._sync_dataset_fps()
            self._recorder = self._new_writer()
        if self._rec is None:
            hw = self.hw
            if hw is None or not hasattr(hw, "rs_cameras"):
                raise RuntimeError("realstack 录制后端需要 RealstackHardwareManager (硬件后端设置不一致)")
            from realstack.apps.collect import chain_frame_checks
            from realstack.collect.recorder import EpisodeRecorder
            if self.is_software_teleop:   # = run_software: gate = TeleopGate, 只有从臂夹爪守卫
                self._rec = EpisodeRecorder(hw.rs_cameras, hw.rs_follower, hw.rs_leader, self._recorder, hw.clock,
                                            fps=int(self.fps), sink=self._sink, gate=hw.rs_gate,
                                            frame_check=self._grip_guard)
            else:
                self._rec = EpisodeRecorder(hw.rs_cameras, hw.rs_follower, hw.rs_leader, self._recorder, hw.clock,
                                            fps=int(self.fps), sink=self._sink,
                                            frame_check=chain_frame_checks(self._watch, self._grip_guard))

    def _dispose_recorder(self):
        rec, w = self._rec, self._recorder
        self._rec = self._recorder = None
        if rec is not None:
            try:
                rec.close()
            except Exception as e:  # noqa: BLE001
                print(f"[RealstackRecorderController] EpisodeRecorder.close: {e!r}")
        close = getattr(w, "close", None)
        if close is not None:
            try:
                close()
            except Exception as e:  # noqa: BLE001
                print(f"[RealstackRecorderController] writer.close: {e!r}")

    def _meta(self) -> dict:
        if self.is_software_teleop:
            from realstack.apps.collect import _label_meta
            prof = self.hw.profile
            th = self.hw.teleop_health() if hasattr(self.hw, "teleop_health") else {}
            return {**_label_meta(prof, "software_teleop"), "action_label": "leader_raw", "writer": self.writer_name,
                    "task": self.task, "source": "nero_data_ui", "profile": prof.name,
                    "run_dir": th.get("run_dir", "")}
        return {"collect_mode": "firmware_linkage", "leader_gripper_scale": 1.0, "action_label": "leader_raw",
                "writer": "lerobot16", "task": self.task, "source": "nero_data_ui"}

    def set_dataset(self, dataset_dir: Optional[Path], task: str = None):
        if self._state != RecState.IDLE:
            return
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
        if task is not None:
            self.task = task
        self._dispose_recorder()

    def set_fps(self, fps: int):
        if self._state != RecState.IDLE:
            return
        fps = int(fps)
        if fps == self.fps:
            return
        self.fps = fps
        self.fps_changed.emit(fps)

    # ------------------------------------------------------------------ 查询
    def is_saving(self) -> bool:
        return self._state == RecState.SAVING

    def state(self) -> RecState:
        return self._state

    def frame_count(self) -> int:
        return int(self._rec.frame_count) if self._rec is not None else 0

    def last_save_ts(self) -> float:
        return self._last_save_ts

    def _set_state(self, s: RecState):
        if s == self._state:
            return
        self._state = s
        self.state_changed.emit(s)

    def _emit_frames(self, n: int):
        if n != self._emitted_frames:
            self._emitted_frames = n
            self.frame_count_changed.emit(n)

    def _reset_frames(self):
        self._emitted_frames = 0
        self.frame_count_changed.emit(0)

    def _mark_stuck(self):
        self._set_state(RecState.SAVE_FAILED)
        self.save_failed.emit("录制线程卡死 5s 未响应,数据可能不完整,请重启 UI(本会话不能继续 save/discard)")

    # ------------------------------------------------------------------ 主线程轮询
    def _poll(self):
        for ev in self._sink.drain():
            self.events.append(ev)
            if ev.kind in _SAY_KINDS:
                print(f"[realstack rec] {ev.kind}: {ev.data}", file=sys.stderr)
        rec = self._rec
        if rec is None:
            return
        n = int(rec.frame_count)
        if self._state in (RecState.RECORDING, RecState.PAUSED):
            self._emit_frames(n)
        if self._state == RecState.RECORDING:
            now = time.monotonic()
            # 用 2.0s 窗口平滑计算帧率 + 连续 2 个窗口偏低才告警，避免室内自动曝光单秒抖动误报
            if now - self._fps_t0 >= 2.0:
                actual = (n - self._fps_n0) / (now - self._fps_t0)
                self._fps_t0, self._fps_n0 = now, n
                self.actual_fps_changed.emit(actual)
                if actual < self.fps * 0.80:
                    self._low_fps_streak += 1
                    if self._low_fps_streak >= 2:
                        self.low_fps_warning.emit(actual)
                else:
                    self._low_fps_streak = 0
        if self._watch.take_pause_request():
            self.auto_pause(LINKAGE_PAUSE_REASON)
        if self._state == RecState.RECORDING and self.is_software_teleop:
            why = self._teleop_block_reason()
            if why:
                self.auto_pause(why)

    def _teleop_block_reason(self) -> Optional[str]:
        """software_teleop 下不能 / 不该录帧的原因 (None = 可以录)。"""
        hw = self.hw
        if not hw.teleop_running():
            return "软件遥操控制循环没在运行 (先 '🔌 连接'; 从臂不跟随主臂时录的帧无效)"
        mode = hw.safety_mode()
        if mode != "RUNNING":
            return (f"安全态 {mode}: 从臂没在跟随主臂, 期间不录帧。"
                    "经过 HOLD→恢复 的 episode 拼接处会跳变, 建议丢弃重录")
        return None

    # ------------------------------------------------------------------ 状态切换
    def start_or_resume(self):
        if self._state == RecState.SAVING:
            return
        if self._state == RecState.SAVE_FAILED:
            self.cannot_start_in_failed_state.emit()
            return
        if self._state == RecState.IDLE:
            if self.dataset_dir is None:
                self.save_failed.emit(
                    "尚未设置 dataset 输出目录,请按 SPACE 选择目录或在 Settings 里配置 dataset_dir。")
                return
            try:
                self._ensure_recorder()
            except Exception as e:  # noqa: BLE001
                err_str = repr(e)
                print(f"[RealstackRecorderController.start_or_resume FAIL] {err_str}")
                traceback.print_exc()
                self.save_failed.emit(
                    f"无法在 {self.dataset_dir} 上初始化 dataset:\n  {err_str}\n\n"
                    f"请检查:目录里是否有不兼容的旧 LeRobot dataset(features schema / hub 401 等)。\n"
                    f"建议:在 Settings 里换个全新目录,或者手动删掉旧目录后重试。")
                self._set_state(RecState.SAVE_FAILED)
                return
            if self.is_software_teleop:
                why = self._teleop_block_reason()
                if why:
                    self.save_failed.emit(f"拒绝开录: {why}")
                    return
            else:
                from realstack.apps.collect import linkage_check
                ok, msg = linkage_check(self.hw.rs_leader, self.hw.rs_follower, self.hw.clock,
                                        self.linkage_check_tol_deg, n=1)
                print(msg)
                if not ok:
                    self.save_failed.emit(msg.replace("[collect] ", ""))
                    return
            self._watch.reset()
            self._grip_guard.reset()
            try:
                self._rec.start(self._meta())
            except Exception as e:  # noqa: BLE001
                self.save_failed.emit(f"无法开始录制: {e!r}")
                return
            self._reset_frames()
        elif self._state == RecState.PAUSED:
            if self.is_software_teleop:
                why = self._teleop_block_reason()
                if why:
                    self.save_failed.emit(f"无法继续录制: {why}")
                    return
            try:
                self._rec.start()
            except ContractError as e:
                self.save_failed.emit(f"无法继续录制: {e}")
                return
        else:   # RECORDING
            return
        self._fps_t0, self._fps_n0 = time.monotonic(), self.frame_count()
        self._low_fps_streak = 0
        self._set_state(RecState.RECORDING)

    def _pause_rec(self) -> bool:
        try:
            self._rec.pause()
        except ContractError:
            self._mark_stuck()
            return False
        self._poll_frames_only()
        return True

    def _poll_frames_only(self):
        if self._rec is not None:
            self._emit_frames(int(self._rec.frame_count))

    def pause(self):
        if self._state == RecState.RECORDING:
            if not self._pause_rec():
                return
            self._set_state(RecState.PAUSED)

    def auto_pause(self, reason: str):
        if self._state != RecState.RECORDING:
            return
        if not self._pause_rec():
            return
        self._set_state(RecState.PAUSED)
        self.auto_paused.emit(reason)

    def save(self):
        if self._state not in (RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED):
            return
        if self.frame_count() == 0 and self._state != RecState.SAVE_FAILED:
            return
        if self._rec is None or self._recorder is None:
            self.save_failed.emit("recorder not initialized")
            self._set_state(RecState.SAVE_FAILED)
            return
        if self._state == RecState.RECORDING and not self._pause_rec():   # 先在主线程停录制线程 (= 旧)
            return
        if self._save_thread is not None and self._save_thread.isRunning():
            self.save_failed.emit("上一次保存线程未退出,无法再次 save,请重启 UI")
            self._set_state(RecState.SAVE_FAILED)
            return
        self._set_state(RecState.SAVING)
        self._saving_ep_idx = int(self._recorder.next_idx)
        t = _SaveThread(self._rec)
        t.succeeded.connect(self._on_save_ok)
        t.empty.connect(self._on_save_empty)
        t.committed.connect(self._on_save_committed)
        t.failed.connect(self._on_save_fail)
        self._save_thread = t
        t.start()

    def _teardown_save_thread(self):
        t = self._save_thread
        if t is None:
            return
        t.quit()
        if not t.wait(5000):
            print("[_teardown_save_thread WARN] save thread wait timeout 5s, abandoning; 请重启 UI")
            return
        t.deleteLater()
        self._save_thread = None

    def _saved(self, path: str):
        self.episode_saved.emit(path, self._saving_ep_idx)
        self._last_save_ts = time.monotonic()
        self._reset_frames()
        self._set_state(RecState.IDLE)

    def _on_save_ok(self, path: str):
        self._saved(path)
        self._teardown_save_thread()

    def _on_save_committed(self, path: str, detail: str):
        self._saved(path)
        self._teardown_save_thread()
        self.info_message.emit("已保存 (侧车写失败)",
                               "episode 已保存, 数据完整可用, 不要重录。\n"
                               f"只是侧车 meta/realstack_episodes.jsonl 写失败:\n  {detail}")

    def _on_save_empty(self, detail: str):
        self._reset_frames()
        self._set_state(RecState.IDLE)
        self._teardown_save_thread()
        self.save_failed.emit(f"本条 episode 没有可保存的帧, 已丢弃并回到 IDLE:\n  {detail}")

    def _on_save_fail(self, err: str):
        self.save_failed.emit(err)
        self._set_state(RecState.SAVE_FAILED)
        self._teardown_save_thread()

    def discard(self):
        if self._state == RecState.SAVING and self._save_thread is not None:
            self._save_thread.wait(5000)
            self._teardown_save_thread()
        if self._rec is not None:
            try:
                self._rec.discard()
            except ContractError as e:
                if getattr(self._rec, "_stuck", False):   # 录制线程 join 超时 (= 旧 P1-1)
                    self._mark_stuck()
                    return
                self.save_failed.emit(str(e))     # 写盘器未能删除 episode 目录: 已回 IDLE, 提示人工处理
        self._reset_frames()
        self._set_state(RecState.IDLE)

    def add_frame(self, qpos, action, rgb_wrist, rgb_high):
        """旧 API (已废弃, 仅旧单测用); realstack 后端由 EpisodeRecorder 线程录帧, 这里 no-op。"""
        print("[RealstackRecorderController.add_frame] ignored — realstack 后端由 EpisodeRecorder 录帧")

    # ------------------------------------------------------------------ finalize (= 旧)
    def saved_episode_count(self) -> int:
        w = self._recorder
        if w is not None and hasattr(w, "saved_indices"):          # B 格式: 侧车登记的 = 已保存
            try:
                return len(w.saved_indices())
            except Exception:  # noqa: BLE001
                pass
        if self.dataset_dir is not None and self.writer_name == "agilex_raw8":
            from realstack.collect.base import sidecar_indices
            from realstack.collect.writers.agilex_raw import SIDECAR
            try:
                return len(sidecar_indices(Path(self.dataset_dir) / SIDECAR))
            except Exception:  # noqa: BLE001
                return 0
        if w is not None and getattr(w, "ds", None) is not None:
            try:
                return int(w.ds.meta.total_episodes)
            except Exception:  # noqa: BLE001
                pass
        ds_dir = self.dataset_dir
        if ds_dir is not None:
            info_json = Path(ds_dir) / "meta" / "info.json"
            if info_json.exists():
                try:
                    import json
                    with open(info_json, encoding="utf-8") as f:
                        return int(json.load(f).get("total_episodes", 0))
                except Exception:  # noqa: BLE001
                    pass
        return 0

    def is_finalizing(self) -> bool:
        return self._finalize_thread is not None

    def finalize_dataset(self):
        if self._state in (RecState.RECORDING, RecState.SAVING, RecState.SAVE_FAILED):
            self.finalize_failed.emit(f"当前状态 {self._state.name} 不能 finalize,请先 SAVE / DISCARD")
            return
        if self._finalize_thread is not None:
            self.finalize_failed.emit("已有 finalize 在跑(或上次超时未退,请重启 UI)")
            return
        if self._recorder is None or self.saved_episode_count() == 0:
            if self._recorder is None and self.saved_episode_count() > 0:
                try:
                    if self.dataset_dir is None:
                        raise RuntimeError("dataset_dir 未设置")
                    self._recorder = self._new_writer()
                except Exception as e:  # noqa: BLE001
                    self.finalize_started.emit()
                    self.finalize_failed.emit(f"无法加载 dataset: {e!r}")
                    return
            else:
                self.finalize_started.emit()
                self.finalize_succeeded.emit({"episodes": 0, "stats_path": "", "wrote": False})
                return
        self.finalize_started.emit()
        t = _FinalizeThread(self._recorder)
        t.succeeded.connect(self._on_finalize_ok)
        t.failed.connect(self._on_finalize_fail)
        self._finalize_thread = t
        t.start()

    def _teardown_finalize_thread(self):
        t = self._finalize_thread
        if t is None:
            return
        t.quit()
        if not t.wait(10000):
            print("[_teardown_finalize_thread WARN] wait timeout 10s, abandoning; 请重启 UI")
            return
        t.deleteLater()
        self._finalize_thread = None

    def _on_finalize_ok(self, r: dict):
        self.finalize_succeeded.emit(r)
        self._teardown_finalize_thread()

    def _on_finalize_fail(self, err: str):
        self.finalize_failed.emit(err)
        self._teardown_finalize_thread()
