"""录制状态机 + 后台 save QThread + 独立 30Hz 录制 QThread.

与 ``data_pipeline.core.recorder`` 的真实接口对齐:

  * ``LeRobotRecorder`` 自己维护 LeRobotDataset 的 episode_buffer(图像直接落 png).
  * ``EpisodeBuffer`` 是另一个轻量 wrapper,记 frame_count / ts / diag,
    必须传给 ``recorder.save(buf)``(否则参数缺失;且 len(buf)==0 会抛).
  * ``recorder.discard()`` 清 ds 内部 buffer + temp png,Controller 再 ``buf.clear()``.

UI / RecorderController 负责:
  * 进入 RECORDING → 起 ``_RecordThread``,该线程以严格 1/fps deadline 循环
    拉 snapshot → cvtColor → ``recorder.add_frame(...)`` → ``self._buffer.note_frame``;
  * 离开 RECORDING(pause/save/discard/auto_pause)→ 停 ``_RecordThread``;
  * SAVE -> 后台 ``_SaveThread`` ``recorder.save(self._buffer)``;
  * 成功后清空 buffer,失败保留(SAVE_FAILED 状态用户可重试 save);
  * DISCARD -> ``recorder.discard()`` + ``buffer.clear()``.

Phase C 改造(2026-06-05):录制循环从 PyQt 主线程搬到独立 QThread,
LeRobot / ALOHA / Diffusion Policy 同款。主线程只保留 10Hz 预览 tick,
add_frame() 旧 API 保留(测试 + 兼容)但 LiveView 不再调用。
"""
import sys
import threading
import time
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import cv2  # noqa: F401  # 仅 _RecordThread 用,顶部 import 让线程内更轻
except Exception:   # pragma: no cover - 测试环境可能不带 cv2
    cv2 = None

from PyQt6.QtCore import QObject, QThread, pyqtSignal

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from data_pipeline.core.recorder import LeRobotRecorder, EpisodeBuffer


class RecState(Enum):
    IDLE = auto()
    RECORDING = auto()
    PAUSED = auto()
    SAVING = auto()
    SAVE_FAILED = auto()


class _SaveThread(QThread):
    """后台 save:成功 emit (path, ep_idx);失败 emit (err_str)."""
    succeeded = pyqtSignal(str, int)
    failed = pyqtSignal(str)

    def __init__(self, recorder, buffer: EpisodeBuffer, ep_idx_for_signal: int):
        super().__init__()
        self._recorder = recorder
        self._buffer = buffer
        self._ep_idx = ep_idx_for_signal

    def run(self):
        try:
            path = self._recorder.save(self._buffer)
            self.succeeded.emit(str(path), self._ep_idx)
        except Exception as e:
            self.failed.emit(repr(e))


class _FinalizeThread(QThread):
    """A2: 后台计算并写 meta/stats.json.

    实测:聚合用的是 LeRobotDataset.meta.episodes_stats(save_episode 时已经
    算好的 dict),纯 numpy aggregate,5 ep 耗时 < 1ms;真正落盘也只写一个 json
    (几十 KB)。理论上同步调也行,套 QThread 只为统一进度对话框路径 + 防御
    未来 LeRobot 改成更重的实现。
    """
    succeeded = pyqtSignal(dict)   # finalize_stats 返回值
    failed = pyqtSignal(str)

    def __init__(self, recorder):
        super().__init__()
        self._recorder = recorder

    def run(self):
        try:
            r = self._recorder.finalize_stats()
            self.succeeded.emit(r)
        except Exception as e:
            self.failed.emit(repr(e))


class _RecordThread(QThread):
    """独立 30Hz 录制线程,行业标准做法(LeRobot/ALOHA/DP 共识)。

    每个 tick(1/fps 秒)做:
      1. hw.get_*_snapshot()  — CamStreamer / CanStreamer 内部有 lock,
         天然 thread-safe。
      2. cvtColor BGR→RGB(40-50 微秒,搬出主线程让 Qt event loop 不被卡)。
      3. recorder.add_frame()  + buffer.note_frame()。
         LeRobotDataset.add_frame 与 EpisodeBuffer.note_frame 都**不是
         thread-safe**;Phase C 保证 _RecordThread 是唯一 writer,主线程
         不再调 add_frame / note_frame,所以单 writer 模型成立,无需 lock。
      4. emit frame_recorded(count) / actual_fps_updated(fps) 给 UI 刷 header。

    deadline 调度:用 monotonic next_deadline,严格按 +1/fps 累加,即使
    单 tick 跑超也只在 catch-up > 5*dt 时跳到 now,保证长时录制时累计漂移
    在 ±dt 内(LeRobot precise_sleep 同款)。

    Windows 默认 timer 分辨率 15.6ms,run() 顶部调 timeBeginPeriod(1) 把
    分辨率提到 1ms;run() 退出时 timeEndPeriod(1) 还原。否则 time.sleep(0.005)
    会被 round 到 ~16ms,30Hz (33ms) 直接错位。

    数据缺失策略:任一 snapshot 缺(刚 connect / cam 重连中 / can stall) →
    跳过这一帧不写,deadline 继续推进,与下游 cam_stalled / can_disconnected
    检测解耦(自动 pause 由 LiveView 接 cam_stalled / can_disconnected 触发,
    本线程仅 best-effort)。
    """
    frame_recorded = pyqtSignal(int)         # frame_count (累计)
    actual_fps_updated = pyqtSignal(float)   # 1Hz 报告
    error_emitted = pyqtSignal(str)          # add_frame 单次抛错

    def __init__(self, controller: "RecorderController", hw, fps: int = 30):
        super().__init__()
        self._ctrl = controller
        self._hw = hw
        self._fps = max(1, int(fps))
        self._target_dt = 1.0 / self._fps
        # threading.Event 而不是 QAtomicInt — 跨 OS / 跨 Python 都最稳的 stop 通知
        self._stop = threading.Event()
        # P1-2: 缓存上次拉到的 cam frame_idx,稳态下 record tick 与 cam tick 同 30Hz
        # 但相位独立,偶尔会连续两 tick 拿同一帧(→ 训练数据有重复帧)。要求至少
        # 其中一个 cam 是新帧才 add_frame;两路都旧 → 跳过(deadline 仍推进)。
        self._last_wrist_idx = -1
        self._last_high_idx = -1

    def stop(self):
        """主线程调:通知线程退出。run() 一轮最多 1/fps 秒,join 1.5s 充裕。"""
        self._stop.set()

    def run(self):  # noqa: C901 — 控制流必须紧凑,拆函数反而割裂上下文
        # Windows: 提高 timer 分辨率到 1ms,否则 sleep / precise_sleep 全错位
        _winmm = None
        if sys.platform == "win32":
            try:
                import ctypes
                _winmm = ctypes.windll.winmm
                _winmm.timeBeginPeriod(1)
            except Exception:
                _winmm = None

        try:
            self._run_loop()
        finally:
            if _winmm is not None:
                try:
                    _winmm.timeEndPeriod(1)
                except Exception:
                    pass

    def _run_loop(self):
        # cv2 仅用于 cvtColor;import 失败时 fallback 用 ndarray 翻转 channel
        local_cv2 = cv2
        perf = time.perf_counter
        mono = time.monotonic

        next_deadline = perf()
        last_fps_report = next_deadline
        report_frames = 0
        frame_count = 0

        while not self._stop.is_set():
            now = perf()
            if now < next_deadline:
                self._precise_sleep(next_deadline - now)
                continue
            # 推进 deadline;若严重落后(>5dt,例如 sleep 后系统抢占 / GC)
            # 跳到 now,避免连续触发 catch-up 把 CPU 跑满
            next_deadline += self._target_dt
            if now > next_deadline + self._target_dt * 5:
                next_deadline = now + self._target_dt

            # --- 拉 snapshot (hw streamer 自带 lock) ---
            ws = self._hw.get_cam_wrist_snapshot()
            hs = self._hw.get_cam_high_snapshot()
            leader = self._hw.get_leader_snapshot()
            follower = self._hw.get_follower_snapshot()

            # best-effort:任一缺帧跳过(stall 检测由 LiveView 走 frame_idx)
            if ws is None or ws.rgb is None:
                continue
            if hs is None or hs.rgb is None:
                continue
            if leader is None or follower is None:
                continue

            # P1-1: cam frame age 守门 — 单 cam 卡死时另一路仍在更新,旧的去重
            # 逻辑 (w_new or h_new) 会让卡死那路的旧 rgb 跟另一路新 rgb 一起写盘,
            # 直到 LiveView 10Hz stall 检测 × 10 tick ≈ 1s 才触发 auto_pause,
            # 期间 1s × 30Hz = 30 帧脏数据进 mp4。物理 30fps 单帧 33ms,200ms 阈值
            # 给 6 帧裕量(USB jitter + 主线程偶发抢占),仍能在 LiveView stall 检测
            # 触发前过滤掉绝大多数 stall 中的脏帧。
            now_mono = mono()
            w_age = now_mono - (ws.capture_ts or now_mono)
            h_age = now_mono - (hs.capture_ts or now_mono)
            if w_age > 0.2 or h_age > 0.2:
                continue

            # P1-2: 相位混叠去重 — 至少一个 cam 是新帧才 add_frame,
            # 两路都旧说明本 tick 撞到 cam tick 间隙(record 30Hz / cam 30Hz 但相位独立),
            # 跳过避免连续两 tick 写入完全相同的 rgb_w/rgb_h(训练时是重复帧)。
            # deadline 已经在上面推进,跳过这帧不影响调度节奏。
            w_new = ws.frame_idx != self._last_wrist_idx
            h_new = hs.frame_idx != self._last_high_idx
            if not (w_new or h_new):
                continue
            self._last_wrist_idx = ws.frame_idx
            self._last_high_idx = hs.frame_idx

            # BGR → RGB(CamStreamer 给的是 OpenCV 原生 BGR)
            if local_cv2 is not None:
                rgb_w = local_cv2.cvtColor(ws.rgb, local_cv2.COLOR_BGR2RGB)
                rgb_h = local_cv2.cvtColor(hs.rgb, local_cv2.COLOR_BGR2RGB)
            else:
                rgb_w = np.ascontiguousarray(ws.rgb[..., ::-1])
                rgb_h = np.ascontiguousarray(hs.rgb[..., ::-1])

            qpos = np.zeros(16, dtype=np.float32)
            qpos[0:7] = follower.joints_deg[:7]
            # v7 修 causal confusion: state.grip = follower 真实夹爪 readback,
            # action.grip = leader 命令 → 天然主从跟随差 (±数十 mm) → 破 copycat。
            # 旧版两者都 = leader.gripper_mm 完全相同 → 模型复读夹爪 state 不学视觉。
            # 读不到 (effector None / SDK 异常) 兜底 leader (退化旧行为不崩盘);
            # Linux check_grip_lead QA 验 a≠s 会抓出系统性兜底。
            _fg = self._hw.get_follower_gripper_mm()
            qpos[7] = _fg if _fg is not None else leader.gripper_mm
            action = np.zeros(16, dtype=np.float32)
            action[0:7] = leader.joints_deg[:7]
            action[7] = leader.gripper_mm

            try:
                self._ctrl._recorder.add_frame(qpos, action, rgb_w, rgb_h)
            except Exception as e:
                # 单帧失败不打断 session,记 stderr + emit;LiveView 不一定接,
                # 但至少 controller 之外能看到。RecorderController.save_failed
                # 是 session 级失败,这里不复用。
                msg = f"[RecorderController add_frame FAIL] {e!r}"
                print(msg)
                self.error_emitted.emit(repr(e))
                continue

            # 单 writer 模型:_RecordThread 是 _buffer 唯一 writer,无需 lock
            self._ctrl._buffer.note_frame(mono(), {})
            # _frame_count 主线程只读不写(_reset_episode 走主线程,但那时
            # _RecordThread 已 stop+wait,见 RecorderController._stop_record_thread)
            frame_count += 1
            self._ctrl._frame_count = frame_count
            report_frames += 1
            self.frame_recorded.emit(frame_count)

            # 1Hz 实测 fps 报告 — UI header + low_fps_warning 都靠它
            if now - last_fps_report >= 1.0:
                actual = report_frames / (now - last_fps_report)
                self.actual_fps_updated.emit(actual)
                report_frames = 0
                last_fps_report = now

    @staticmethod
    def _precise_sleep(dt: float):
        """Windows precise sleep:大头 sleep + 末段 spin。

        参考 LeRobot lerobot.common.utils.utils.precise_wait:
          * dt > 5ms:sleep(dt - 5ms - 1ms margin),最后 5ms 用 busy spin
          * dt ≤ 5ms:全 spin,sleep(0) 容易被 round 到 ~16ms 反而过冲
        """
        if dt <= 0:
            return
        spin_threshold = 0.005   # 5ms
        sleep_margin = 0.001     # 1ms 留给 schedule jitter
        deadline = time.perf_counter() + dt
        sleep_for = dt - spin_threshold - sleep_margin
        if sleep_for > 0:
            time.sleep(sleep_for)
        # busy spin 余下
        while time.perf_counter() < deadline:
            pass


class RecorderController(QObject):
    state_changed = pyqtSignal(object)              # RecState
    frame_count_changed = pyqtSignal(int)
    actual_fps_changed = pyqtSignal(float)
    episode_saved = pyqtSignal(str, int)            # path, ep_idx
    save_failed = pyqtSignal(str)
    low_fps_warning = pyqtSignal(float)
    # B1: SAVE_FAILED 下按 SPACE 不能再走 _reset_episode(会无声销毁未保存 buffer),
    # 改成发这个信号让 UI 提示用户先 SAVE 重试 / DISCARD 丢弃
    cannot_start_in_failed_state = pyqtSignal()
    # B8: LeRobot resume 失败后切到时间戳子目录,UI 需要持久化新路径 + 告知用户
    dataset_fallback = pyqtSignal(str, str)         # old_dir, new_dir
    # A1: LiveView 检测到某 cam 连续 N tick 没新 frame_idx → emit cam_name
    # ("wrist" / "high")。只在 RECORDING 状态 emit,IDLE 不打扰。
    # 自动 pause / 弹窗路径在 C5 接入(本期不实现)。
    cam_stalled = pyqtSignal(str)
    # C5: 硬件异常导致 RECORDING 被自动切到 PAUSED。reason 是给用户看的中文短描述
    # (如 "wrist 摄像头卡帧" / "CAN 断开")。只在 RECORDING → PAUSED 这次转换上
    # emit 一次,LiveView 弹模态 QMessageBox 让用户三选一(保存 / 丢弃 / 等恢复)。
    # 多源 stall 同时发(cam_wrist + cam_high + CAN 一起死)只会触发一次 — 第一次
    # 调进 auto_pause 时状态从 RECORDING 切走,后续调用因状态不再是 RECORDING 自然 no-op。
    auto_paused = pyqtSignal(str)
    # A2: stats.json finalize 进度
    finalize_started = pyqtSignal()
    finalize_succeeded = pyqtSignal(dict)   # {'episodes': N, 'stats_path': str, 'wrote': bool}
    finalize_failed = pyqtSignal(str)
    # A4: fps 变更通知。LiveView 用它重算 add_frame deadline,
    # Settings 不需要 — Settings 是 fps 的"源",改动来自它自己。
    # 注意:set_fps 内部已经卡了 _recorder is None,所以 fps_changed 只会在
    # IDLE + 还没建 recorder 的时候 emit,LiveView 重设 deadline 与 LeRobotRecorder
    # 内部 mp4 timebase 不会错位。
    fps_changed = pyqtSignal(int)

    def __init__(self, hw, dataset_dir: Optional[Path], task: str, fps: int = 30):
        super().__init__()
        self.hw = hw
        # S4: dataset_dir 允许 None。Path(None) 会 TypeError,显式判一下。
        # _ensure_recorder 已对 None 抛 RuntimeError 兜底;LiveView._ensure_session_chosen
        # 才是正经入口。
        # P0: 二次防御 — 传入的 dataset_dir 不存在(用户改/删/移动了目录)→ 置 None,
        # 避免下次 _ensure_recorder 调 LeRobotRecorder(dataset_dir=旧路径) 触发 resume 崩。
        # 主防御在 main_window.py 创建 RecorderController 之前;这里兜底防外部直接 new。
        _dd = Path(dataset_dir) if dataset_dir is not None else None
        if _dd is not None and not _dd.exists():
            print(f"[RecorderController.__init__] dataset_dir 不存在: {_dd},已重置为 None")
            _dd = None
        self.dataset_dir = _dd
        self.task = task
        self.fps = fps
        self._state = RecState.IDLE
        self._frame_count = 0
        self._save_thread: Optional[_SaveThread] = None
        # A2: stats.json finalize 后台线程(同时只能有 1 个)
        self._finalize_thread: Optional[_FinalizeThread] = None
        # B5: 最近一次 save 成功的 monotonic 时间戳;0.0 表示本次进程从未 save 成功。
        # LiveView header 用 (monotonic() - _last_save_ts) 算 "last save: Ns ago"。
        self._last_save_ts: float = 0.0

        # 懒加载:LeRobotRecorder __init__ 会试图加载 dataset(可能挂在 hub 404)
        # 延迟到第一次 add_frame / save 时建,这样 UI 启动不挂
        self._recorder: Optional[LeRobotRecorder] = None
        self._buffer = EpisodeBuffer()

        # Phase C: 30Hz 录制线程,RECORDING 状态期间独占运行。
        # _RecordThread 是 _buffer / _frame_count 的唯一 writer;主线程只读。
        self._record_thread: Optional[_RecordThread] = None

    def _ensure_recorder(self):
        """懒初始化 LeRobotRecorder."""
        if self._recorder is None:
            # B7: dataset_dir 可能被 Settings 清空 → LeRobotRecorder(dataset_dir=None)
            # 会建个名为 "None" 的目录。Live View 的 _ensure_session_chosen 本就会
            # 拦在前面,这里只是兜底防御。
            if self.dataset_dir is None:
                raise RuntimeError(
                    "dataset_dir 未设置,请先在 Live View 弹窗或 Settings 里指定输出目录"
                )
            self._recorder = LeRobotRecorder(
                dataset_dir=str(self.dataset_dir),
                task=self.task,
                fps=self.fps,
            )

    def set_dataset(self, dataset_dir: Optional[Path], task: str = None):
        """切换 dataset(运行时,需 IDLE 状态)。

        B7: dataset_dir 允许 None — 用户在 Settings 里清空 dataset_dir 框 → Apply。
        清空后 dataset_dir = None,_recorder 被丢弃,下次用户在 LiveView 按 SPACE
        会触发 _ensure_session_chosen 重新弹目录对话框。
        """
        if self._state != RecState.IDLE:
            return
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else None
        if task is not None:
            self.task = task
        self._recorder = None   # 强制重新懒加载
        self._buffer.clear()

    def set_fps(self, fps: int):
        """改 fps,IDLE 时立即生效.

        注意:fps 只在**下次 set_dataset**(切到新目录) 或者 recorder 还没初始化时 生效;
        正在用的 recorder 不重建,避免 LeRobot resume 坏掉内部状态(已实测会
        出 "index out of bounds" / 401 等)。
        如果用户希望 fps 立刻生效,应该同时切到一个**新的** dataset_dir。

        A4: 即便 _recorder 已经建好(老 mp4 timebase 锁定),LiveView 的
        add_frame deadline 仍按 self.fps 走 — IDLE 时改 fps 至少 tick 节奏对了,
        下一条 ep 切到新 dataset_dir 就完全对齐。fps_changed signal 让 LiveView
        立刻重算 deadline。
        """
        if self._state != RecState.IDLE:
            return
        fps = int(fps)
        if fps == self.fps:
            return
        self.fps = fps
        # 只在 _recorder 还没建时才"重建"(本来就要 lazy 建,新 fps 会用上)
        # 已经建过的不动,避免 LeRobot resume bug
        if self._recorder is None:
            pass   # _ensure_recorder 下次会用新 fps
        self.fps_changed.emit(fps)


    # ── 状态查询 ──────────────────────────────────
    def is_saving(self) -> bool:
        return self._state == RecState.SAVING

    def state(self) -> RecState:
        return self._state

    def frame_count(self) -> int:
        return self._frame_count

    def last_save_ts(self) -> float:
        """B5: 最近一次 save 成功的 monotonic 时间戳;0.0 表示从未 save 成功。"""
        return self._last_save_ts

    # ── 状态切换 ──────────────────────────────────
    def _set_state(self, s: RecState):
        if s == self._state:
            return
        self._state = s
        self.state_changed.emit(s)

    def _reset_episode(self):
        """放弃当前 ep:清 recorder 内部 buffer + 自身 buffer + frame_count.

        前置:调用方必须确保 _RecordThread 已停(否则 single-writer 不变量
        被打破)。RecorderController 内部所有路径(discard / _on_save_ok)都
        是先 _stop_record_thread() 再 _reset_episode。
        """
        if self._recorder is not None:
            try:
                self._recorder.discard()
            except Exception as e:
                print(f"[RecorderController._reset_episode warn] discard: {e!r}")
        self._buffer.clear()
        self._frame_count = 0
        self.frame_count_changed.emit(0)

    # ── Phase C: _RecordThread 生命周期 ───────────────
    def _start_record_thread(self):
        """RECORDING 状态进入时调一次。重复调安全(已 running 直接返回)。"""
        if self.hw is None:
            # 单元测试场景(hw=None)— 不起线程,保留 add_frame() 旧 API 给测试用
            return
        if self._record_thread is not None and self._record_thread.isRunning():
            return
        t = _RecordThread(self, self.hw, fps=self.fps)
        t.frame_recorded.connect(self.frame_count_changed)
        t.actual_fps_updated.connect(self._on_record_thread_actual_fps)
        # error_emitted 单帧失败 — 不打断 session,只让上层有机会 log
        # (LiveView 不接,默认 stderr 即可)
        self._record_thread = t
        t.start()

    def _stop_record_thread(self) -> bool:
        """RECORDING 离开时调(pause/save/discard/auto_pause)。

        P1-1: wait 5s 对齐 _SaveThread.wait;**失败返回 False** + 置 SAVE_FAILED
        + emit save_failed(给 LiveView 弹错让用户重启 UI),并**保留** _record_thread
        引用(线程仍可能持有 _buffer / ds.episode_buffer 写权),禁止后续 save 撞同
        一 buffer。返回 True 表示线程已干净退出,调用方可继续 save/discard。
        正常路径(thread is None / 已退)直接 True。"""
        t = self._record_thread
        if t is None:
            return True
        t.stop()
        if t.isRunning():
            t.quit()
            if not t.wait(5000):
                print("[RecorderController._stop_record_thread WARN] "
                      "record thread wait 5s timeout — abandon save, mark SAVE_FAILED")
                # 不清 _record_thread / 不 deleteLater — 线程还活,deleteLater 会爆。
                # 用户只能重启 UI(进程退出时 OS 回收线程)。
                self._set_state(RecState.SAVE_FAILED)
                self.save_failed.emit(
                    "录制线程卡死 5s 未响应,数据可能不完整,请重启 UI(本会话不能继续 save/discard)"
                )
                return False
        try:
            t.deleteLater()
        except Exception:
            pass
        self._record_thread = None
        return True

    def _on_record_thread_actual_fps(self, actual: float):
        """1Hz 实测 fps 转发 + 低帧率告警(原 add_frame 内逻辑搬出来)。"""
        self.actual_fps_changed.emit(actual)
        if actual < self.fps * 0.85:
            self.low_fps_warning.emit(actual)

    def start_or_resume(self):
        if self._state == RecState.SAVING:
            return
        # B1: SAVE_FAILED 不能直接走 _reset_episode(会无声丢失上一条未保存 buffer)。
        # 用户必须显式 SAVE 重试 或 DISCARD,这里只发信号让 UI 提示。
        if self._state == RecState.SAVE_FAILED:
            self.cannot_start_in_failed_state.emit()
            return
        if self._state == RecState.IDLE:
            # R5: dataset_dir 为 None 时直接退,避免 _ensure_recorder 抛
            # AttributeError → 进 fallback 分支 → "new dir err" 误导提示。
            # LiveView._ensure_session_chosen 本就该挡在前面,这里只是兜底。
            if self.dataset_dir is None:
                self.save_failed.emit(
                    "尚未设置 dataset 输出目录,请按 SPACE 选择目录或在 Settings 里配置 dataset_dir。"
                )
                return
            # 第一次录制:确保 recorder 已建(可能首次需 dataset 创建,几秒延迟)
            # P0-A (Bug A): 旧代码 resume 失败会**默默**把 dataset_dir 改名
            # 叠 timestamp 后缀 → 用户每次重启都看到一堆 *_YYYYMMDD_HHMMSS 目录,
            # 还以为自己选的目录消失了。Recorder 侧已经修了"0-ep info.json 也走
            # 新建路径"(治掉 401 → 不再触发本 fallback);若 _ensure_recorder
            # 仍抛(features schema 冲突 / 真有数据 resume 失败 等),保留 buffer
            # 状态,把真错冒给用户让 ta 自己决策(改目录 / 删旧目录),禁止 UI 改名。
            try:
                self._ensure_recorder()
            except Exception as e:
                err_str = repr(e)
                print(f"[RecorderController.start_or_resume FAIL] {err_str}")
                import traceback
                traceback.print_exc()
                self.save_failed.emit(
                    f"无法在 {self.dataset_dir} 上初始化 dataset:\n  {err_str}\n\n"
                    f"请检查:目录里是否有不兼容的旧 LeRobot dataset(features schema / hub 401 等)。\n"
                    f"建议:在 Settings 里换个全新目录,或者手动删掉旧目录后重试。"
                )
                self._set_state(RecState.SAVE_FAILED)
                return
            self._reset_episode()
        self._set_state(RecState.RECORDING)
        # Phase C: 进入 RECORDING 起 30Hz 录制线程(IDLE→RECORDING + PAUSED→RECORDING)
        self._start_record_thread()

    def pause(self):
        if self._state == RecState.RECORDING:
            # 先停录制线程,再切状态 — 顺序保证 _buffer 不再被 writer 写
            # P1-1: 停失败已置 SAVE_FAILED + emit save_failed,这里不再切到 PAUSED
            if not self._stop_record_thread():
                return
            self._set_state(RecState.PAUSED)

    def auto_pause(self, reason: str):
        """C5: 硬件异常 → 自动 PAUSE,emit auto_paused(reason) 让 UI 弹三选项窗。

        只在 RECORDING 状态触发;其它状态(PAUSED/IDLE/SAVING/SAVE_FAILED)no-op,
        所以多源 stall 同时打(wrist + high + CAN)只会让第一次进来的 reason 生效,
        天然防刷屏。LiveView 弹窗时 cam_stalled / can_disconnected 仍可能在打,
        但状态已经是 PAUSED,后续 auto_pause 调用都被这里挡掉。
        """
        if self._state != RecState.RECORDING:
            return
        # 先停 record thread 再切状态 — 与 pause() 同序
        # P1-1: 停失败已置 SAVE_FAILED + emit save_failed,跳过 auto_paused(避免双弹窗)
        if not self._stop_record_thread():
            return
        self._set_state(RecState.PAUSED)
        self.auto_paused.emit(reason)

    def save(self):
        if self._state not in (RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED):
            return
        if self._frame_count == 0 and self._state != RecState.SAVE_FAILED:
            return
        if self._recorder is None:
            self.save_failed.emit("recorder not initialized")
            self._set_state(RecState.SAVE_FAILED)
            return
        # Phase C: 先停 record thread,SAVING 期间不能再有 writer 动 _buffer
        # / ds.episode_buffer(save_episode 会 reset 这俩)
        # P1-1: 停失败已置 SAVE_FAILED + emit save_failed,**禁止** 起 _SaveThread —
        # 否则线程还活着持 buffer,save 会撞同一 buffer 出 UB
        if not self._stop_record_thread():
            return
        # P0-A: _teardown_save_thread 超时后会保留 _save_thread 引用(线程还活,
        # 不能 deleteLater)。这里二次防御:旧线程仍在跑 → 拒绝起新 _SaveThread,
        # 否则会把 _save_thread 引用覆盖掉,旧线程变孤儿且共享 buffer 出 UB。
        if self._save_thread is not None and self._save_thread.isRunning():
            self.save_failed.emit("上一次保存线程未退出,无法再次 save,请重启 UI")
            self._set_state(RecState.SAVE_FAILED)
            return
        self._set_state(RecState.SAVING)
        ep_idx = self._recorder.next_idx
        self._save_thread = _SaveThread(self._recorder, self._buffer, ep_idx)
        self._save_thread.succeeded.connect(self._on_save_ok)
        self._save_thread.failed.connect(self._on_save_fail)
        self._save_thread.start()

    def _teardown_save_thread(self):
        """B3: succeeded/failed signal 在主线程触发时 run() 已经返回,
        所以 quit() + wait() 不会死锁;deleteLater 让 Qt 在事件循环里安全销毁,
        避免 Windows 上偶现的 "QThread: Destroyed while thread is still running"。
        wait 加 5s 超时:LeRobot encode_video 极端 hang 时不死锁 UI,失败 log 出来。

        P0-A: 超时时**不** deleteLater、**不**清引用 — 对活线程调 deleteLater 会
        触发同一致命警告(Qt 析构活 QThread 直接 abort)。留 _save_thread 引用,
        save() 上游检测 isRunning 拒绝起新线程,只能重启 UI(OS 进程回收)。
        参考 _stop_record_thread 同样写法。"""
        t = self._save_thread
        if t is None:
            return
        t.quit()
        if not t.wait(5000):
            print("[_teardown_save_thread WARN] save thread wait timeout 5s, "
                  "abandoning (NOT calling deleteLater on live thread); 请重启 UI")
            # 保留 _save_thread 引用,让 save() 检测 isRunning 拒绝下一轮
            return
        t.deleteLater()
        self._save_thread = None

    def _on_save_ok(self, path: str, ep_idx: int):
        self.episode_saved.emit(path, ep_idx)
        # B5: 记录 save 成功时间(monotonic),LiveView header 显示 "last save: Ns ago"
        self._last_save_ts = time.monotonic()
        # 成功:清 buffer 准备下一条(recorder 的 ds.episode_buffer 已被 save_episode 重置)
        self._buffer.clear()
        self._frame_count = 0
        self.frame_count_changed.emit(0)
        self._set_state(RecState.IDLE)
        self._teardown_save_thread()

    def _on_save_fail(self, err: str):
        # 失败:保留 buffer + recorder.ds.episode_buffer,用户可重试 save 或主动 discard
        self.save_failed.emit(err)
        self._set_state(RecState.SAVE_FAILED)
        self._teardown_save_thread()

    def discard(self):
        if self._state == RecState.SAVING:
            # 等保存线程结束
            if self._save_thread is not None:
                self._save_thread.wait(5000)
                self._teardown_save_thread()
        # Phase C: 录制中按 DISCARD 也要先停 thread,否则 _reset_episode 调
        # ds.discard 与 _RecordThread.add_frame 竞争
        # P1-1: 停失败已置 SAVE_FAILED + emit save_failed,**禁止** 调 _reset_episode
        # (discard 会 reset ds.episode_buffer,跟未死线程撞)
        if not self._stop_record_thread():
            return
        self._reset_episode()
        self._set_state(RecState.IDLE)

    # ── 数据 ──────────────────────────────────────
    def add_frame(self, qpos, action, rgb_wrist, rgb_high):
        """**DEPRECATED (Phase C, 2026-06-05)**:LiveView 不再走这条路径。

        生产录制由 ``_RecordThread`` 在独立线程内直接 ``self._recorder.add_frame``。
        这个方法保留只为:
          1. 兼容现有单元测试(``test_recorder_controller.py`` 用 hw=None,
             ``_start_record_thread`` 早退,测试直接调本方法走纯同步路径)。
          2. 万一外部脚本还在用,保持行为不变。
        正常 UI 路径**不应**调用,否则会和 _RecordThread 竞争 _buffer 写入。
        """
        if self._state != RecState.RECORDING:
            return
        # 防御:_RecordThread 在跑就拒绝(避免 single-writer 不变量被破)
        if self._record_thread is not None and self._record_thread.isRunning():
            print("[RecorderController.add_frame] ignored — _RecordThread is running "
                  "(this method is deprecated, called from non-UI path?)")
            return
        now = time.monotonic()
        try:
            self._recorder.add_frame(qpos, action, rgb_wrist, rgb_high)
        except Exception as e:
            # 单帧失败不打断 session,仅 stderr
            print(f"[RecorderController.add_frame FAIL] {e!r}")
            return
        self._buffer.note_frame(now, {})
        self._frame_count = len(self._buffer)
        self.frame_count_changed.emit(self._frame_count)

        # 实测 fps + low fps 警告(基于 buffer 自带统计)
        elapsed = self._buffer.duration_s()
        if elapsed >= 1.0 and self._frame_count >= 5:
            actual = self._buffer.actual_fps()
            self.actual_fps_changed.emit(actual)
            if actual < self.fps * 0.85:
                self.low_fps_warning.emit(actual)

    # ── A2: stats.json finalize ───────────────────
    def saved_episode_count(self) -> int:
        """已落盘的 ep 数 — 优先用 _recorder 内存值(快),没有再读盘 info.json。

        注意:读盘 IO 30-80ms,绝对**不要**在 _tick / per-frame hot path 调!
        UI 应在 episode_saved / dataset_changed / 进 Maintenance tab 时调一次。"""
        if self._recorder is not None and self._recorder.ds is not None:
            try:
                return int(self._recorder.ds.meta.total_episodes)
            except Exception:
                pass
        # _recorder is None(set_dataset 后未 lazy 重建)→ 读盘兜底
        ds_dir = self.dataset_dir
        if ds_dir is not None:
            info_json = Path(ds_dir) / "meta" / "info.json"
            if info_json.exists():
                try:
                    import json
                    with open(info_json, encoding="utf-8") as f:
                        return int(json.load(f).get("total_episodes", 0))
                except Exception:
                    pass
        return 0

    def is_finalizing(self) -> bool:
        return self._finalize_thread is not None

    def finalize_dataset(self):
        """启后台线程算 + 写 meta/stats.json。

        前置:
          * RECORDING / SAVING / SAVE_FAILED 状态拒绝(模糊语义,先停 / 救)。
          * IDLE 但 recorder 未懒加载 / 0 ep:emit finalize_succeeded(wrote=False)
            让 UI 自己显示 "nothing to do",不抛错。

        进度对话框由调用方(closeEvent / Maintenance tab)自己 wire。
        """
        if self._state in (RecState.RECORDING, RecState.SAVING, RecState.SAVE_FAILED):
            self.finalize_failed.emit(
                f"当前状态 {self._state.name} 不能 finalize,请先 SAVE / DISCARD"
            )
            return
        if self._finalize_thread is not None:
            # P0-A: 覆盖正常 in-flight + 上一轮 teardown 超时孤儿(_finalize_thread
            # 引用被保留)两种情况;后者 isRunning() True,起新线程会孤儿覆盖。
            self.finalize_failed.emit("已有 finalize 在跑(或上次超时未退,请重启 UI)")
            return
        if self._recorder is None or self.saved_episode_count() == 0:
            # 如果 dataset 盘上有 ep(saved_episode_count 已读盘 fallback),
            # 但 _recorder 还没 lazy 建 → 现在建一下再 finalize,而不是 no-op
            if self._recorder is None and self.saved_episode_count() > 0:
                try:
                    self._ensure_recorder()
                except Exception as e:
                    self.finalize_started.emit()
                    self.finalize_failed.emit(f"无法加载 dataset: {e!r}")
                    return
            else:
                # 真的没数据可 finalize
                self.finalize_started.emit()
                self.finalize_succeeded.emit({
                    "episodes": 0,
                    "stats_path": "",
                    "wrote": False,
                })
                return

        self.finalize_started.emit()
        self._finalize_thread = _FinalizeThread(self._recorder)
        self._finalize_thread.succeeded.connect(self._on_finalize_ok)
        self._finalize_thread.failed.connect(self._on_finalize_fail)
        self._finalize_thread.start()

    def _teardown_finalize_thread(self):
        t = self._finalize_thread
        if t is None:
            return
        t.quit()
        # P1-5: 与 _teardown_save_thread 一致 — 加 10s 超时。
        # 现在 finalize 是纯 numpy aggregate (< 10ms),但 LeRobot 若改成更重的
        # 全量 stats 重算可能秒级。裸 wait() hang 会冻 UI 主线程。
        # P0-A: 超时不 deleteLater 不清引用,避免析构活 QThread 致命 abort;
        # finalize_dataset 上游检测 isRunning 拒绝再起。
        if not t.wait(10000):
            print("[_teardown_finalize_thread WARN] wait timeout 10s, "
                  "abandoning (NOT calling deleteLater on live thread); 请重启 UI")
            return
        t.deleteLater()
        self._finalize_thread = None

    def _on_finalize_ok(self, r: dict):
        self.finalize_succeeded.emit(r)
        self._teardown_finalize_thread()

    def _on_finalize_fail(self, err: str):
        self.finalize_failed.emit(err)
        self._teardown_finalize_thread()
