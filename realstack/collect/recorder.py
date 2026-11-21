"""采集节拍器: 严格 1/fps 拍子上组 CollectFrame 交给 EpisodeWriter, 管 episode 生命周期。

对标: nero_data_ui/controllers/recorder_controller.py::_RecordThread (单拍规则, @3f3693e; 冻结纯函数副本
      tests/legacy_ref/record_tick.py::legacy_record_tick) + RecorderController 的 RecState 生命周期
      (IDLE / RECORDING / PAUSED / SAVING / SAVE_FAILED); 节拍 = LeRobot record_loop / precise_sleep 同款
      deadline 累加 (落后 >5 拍才跳到 now)。
差异:
  * 单拍判定顺序与阈值逐条同旧 (tick() 返回的跳过原因标签 = legacy_record_tick 的标签):
      wrist 读不到 → "wrist_missing"; high 读不到 → "high_missing"; 主臂或从臂读不到 → "arm_missing";
      任一相机 age (now − t_capture) > max_cam_age_s (0.2) → "cam_stale";
      两路相机 seq 都与上次写入时相同 → "cam_dup"; 否则组帧交 writer.add。
    旧代码在调 add_frame 之前就更新 last frame_idx (add 失败也已消耗), 这里同序。
    新增 writer 拒收/报错的原因 (旧代码只 print 不计数): FrameRejected → 其 .reason
    (如 "leader_gripper_missing"); 其它 add 异常 → "write_error"。都不杀节拍线程。
    跳过计数按原因累计, save 时经 writer.end(outcome, extra={"skip_counts", ...}) 写进 episode 元数据 (Review Focus 4)。
  * 旧代码 `capture_ts or now` 把 capture_ts == 0 当"未知 → age 0"; 这里 Stamped.t_capture 必有且有限,
    直接用 now − t_capture (不沿用 0 = 新鲜 的怪癖; FakeClock 起点 0 时旧逻辑会放过陈旧帧)。
  * 输入改为 realstack 协议: cameras {"high","wrist"} 的 Camera.read() (已是 RGB, 不再 BGR→RGB;
    从未有帧 CameraError = 旧 snapshot None), leader: LeaderArm.read() (陈旧/从未有 HardwareReadError
    = 旧 leader None), follower: 调用方注入的只读 callable → ArmState (夹爪 None = 旧"读不到从臂夹爪",
    由写盘器回退主臂, copycat 修复规则在写盘器里)。
  * **只读**: 构造参数只有读 callable / 相机 / 主臂读接口, 不持有 arm 对象, 结构上无法 enable / 下发命令
    (firmware_linkage 模式下软件只读)。
  * 线程模型: 节拍线程只在 RECORDING 存在 (= 旧 _start/_stop_record_thread); pause/save/discard 先停线程
    (有界 join, 超时 → SAVE_FAILED 且拒绝后续写盘调用 = 旧 P1-1), 之后才在调用线程上调 writer;
    另有一把锁串行化所有 writer 调用, 任何时刻只有一个线程碰 writer。
  * save 同步执行 (旧 = 后台 _SaveThread; UI 侧需要不卡就自己放 worker 线程), 返回 episode 路径:
      - 成功 → IDLE; 写盘器抛 EmptyEpisodeError (它已自动 discard) → IDLE 并原样重抛给 UI
        (旧: frame_count == 0 时 save 静默 no-op 留在 RECORDING);
      - CommittedError (写盘器: episode 已提交落盘, 只是侧车行写失败) → 当作已保存: IDLE, emit
        "episode_saved_sidecar_failed", 重抛 (UI 提示"已保存但侧车写失败", 不提示丢失/重录);
      - 其它异常 → SAVE_FAILED, 不 discard, 可重试 save (重试会再次调 writer.end) 或 discard。
        两个内置写盘器都在失败时保留本 episode (lerobot16: 恢复 buffer 深拷贝 + png; agilex_raw8: 目录 + 幂等侧车),
        重试真能存下。若某写盘器没保留 (重试得到 EmptyEpisodeError), 改抛带"写盘器未保留该 episode"说明的
        EmptyEpisodeError 并回 IDLE。
      - 写盘器若有 pop_warnings() (lerobot16: "已提交但提交后检查失败"), 成功后逐条 emit "writer_warning"。
  * 超时拍: 节拍线程某拍开始时已迟到 ≥ 1 个 dt (GC / 抢占 / 写盘慢后的追赶拍), 计 overrun_ticks;
    该拍若因"两路无新帧"跳过, 计入 "cam_dup_overrun" 而不是 "cam_dup" (追赶拍撞上同一帧是调度造成的,
    不该把 cam_dup 计数灌大); tick() 的返回标签仍是旧标签 "cam_dup" (逐拍 parity)。
  * 时间基: age 判定要求 Camera.t_capture 与注入 clock 同一时间基 (真机相机 / FakeCamera 用注入 clock)。
    hw/replay/video.py 的 ReplayCamera 用 帧号/fps 打 t_capture, 时间基不同 —— 拿它喂本 recorder (T7 导出 /
    回放重录) 前必须换算到同一时间基或给足够大的 max_cam_age_s, 否则整段被判 cam_stale。
  * close() 之后 tick()/start()/save()/discard()/pause() 一律抛 ContractError。
  * 轮询率 poll_hz (2026-11-11 加, 修 B 格式相机丢帧): 节拍线程按 poll_hz 转 (默认 = fps = 旧行为)。
    写盘器声明 independent_streams = True (agilex_raw8: 各路按自身 ts 去重各自落盘, 由官方 data_sync 事后对齐)
    且没显式给 poll_hz 时, 自动 poll_hz = max(60, 2*fps) = 旧 record_b_raw --loop-hz 60。
    原因: 30 Hz 节拍与相机 30 fps 是两个独立时钟, 拍频 -> 每 ~20 帧漏 1 帧 + 66 ms 空洞 (11-11 50 条实测 ~28.6 fps);
    2x 过采样后每张相机帧都被至少一拍看到。lerobot16 (一拍一行, 帧率 = 数据集 fps) 不受影响。
    过采样时"两路都没新帧"是常态 -> 计 cam_dup_poll (不污染 cam_dup); 写进 meta 的 fps 仍是数据集 fps, 另记 poll_hz。
  * gate (Plan 3 T6 fix, 可选): 每拍最先调用 gate(); 为假 -> 跳过 "not_teleop" (单独计数, 不读相机/臂, 不消耗 seq)。
    software_teleop 用它只在"控制循环正在转发主臂"时录帧 (HOLD / 混合 / 停转发期间从臂不跟主臂, 写进去就是错标签)。
    gate 自身抛异常按假处理。不给 = 旧行为 (firmware_linkage)。
  * frame_check (T6 fix round 2, 可选): 主从都读到后调用 frame_check(leader, follower) -> 跳过原因或 None;
    非空 -> 按该原因跳过 (firmware_linkage 的联动监视 "linkage_diverged")。抛异常 -> 跳过 "frame_check_error"。
  * 孤儿 episode (写盘器若有 orphans(): 例如 agilex_raw8 崩溃留下的无侧车行 episode_<i> 目录): start() 时检查,
    emit "orphan_episodes" + stderr 警告, 不删除; discard 后若当前 episode 目录仍在 (rmtree 失败, 该 index 被卡住)
    → emit "discard_incomplete" 并抛 ContractError。
  * 深度 (2026-11-11 加, 默认关; docs/orbbec_depth_design.md): 写盘器声明 depth_cams (如 ("cam_high",)) 时,
    每拍在组好 CollectFrame 之前对这几路相机调 read_depth(), 把"当时最新的深度"一并交给写盘器 (high_depth +
    stamps["cam_high_depth"]); 深度读不到 / 比 now 旧超过 depth_max_age_s -> 这拍不带深度 (计 depth_counts,
    **不跳过这一帧**: 深度永不挡 RGB / 关节)。开录时把相机 camera_meta() (内参) 交给写盘器 set_camera_meta()。
    depth_cams 为空 (默认 / lerobot16) -> 不调任何深度接口, meta / extra 与之前逐字节相同。
  * 事件 (sink): 跳过原因按"变化沿" emit "collect_skip" (不逐拍刷屏), 另有 collect_state / write_error /
    begin_failed / save_failed / episode_saved / episode_saved_sidecar_failed / writer_warning / orphan_episodes /
    discard_incomplete / record_thread_stuck / closed_with_open_episode。
"""
from __future__ import annotations

import sys
import threading
from collections import Counter
from enum import Enum, auto
from pathlib import Path
from typing import Callable

from realstack.collect.base import (CollectFrame, CommittedError, EmptyEpisodeError, EpisodeWriter,
                                    FrameRejected)
from realstack.core.clock import Clock
from realstack.core.errors import ContractError
from realstack.core.events import EventSink, LoopEvent
from realstack.core.types import ArmState
from realstack.hw.base import Camera, LeaderArm

CAM_HIGH, CAM_WRIST = "high", "wrist"

SKIP_WRIST_MISSING = "wrist_missing"
SKIP_HIGH_MISSING = "high_missing"
SKIP_ARM_MISSING = "arm_missing"
SKIP_CAM_STALE = "cam_stale"
SKIP_CAM_DUP = "cam_dup"
SKIP_WRITE_ERROR = "write_error"
SKIP_CAM_DUP_OVERRUN = "cam_dup_overrun"   # 只作计数键 (tick() 返回值仍是 "cam_dup")
SKIP_NOT_TELEOP = "not_teleop"             # Plan 3 T6 fix: gate() 为假 (software_teleop 非遥操拍, 如 HOLD)
SKIP_CAM_DUP_POLL = "cam_dup_poll"         # 只作计数键: 过采样 (poll_hz > fps) 时两路无新帧 = 正常空拍
OVERSAMPLE_MIN_HZ = 60.0                   # = 旧 record_b_raw --loop-hz 默认


def auto_poll_hz(writer, fps: int, poll_hz: float | None = None) -> float:
    """显式 poll_hz 优先; 否则写盘器 independent_streams -> max(60, 2*fps); 否则 fps (旧行为)。"""
    if poll_hz is not None:
        return float(poll_hz)
    if getattr(writer, "independent_streams", False):
        return max(OVERSAMPLE_MIN_HZ, 2.0 * float(fps))
    return float(fps)


class RecState(Enum):
    IDLE = auto()
    RECORDING = auto()
    PAUSED = auto()
    SAVING = auto()
    SAVE_FAILED = auto()


def _win_timer_begin() -> bool:
    """Windows 默认 sleep 粒度 ~15.6 ms, 30 Hz 拍子需要 1 ms 定时器分辨率 (= 旧 _RecordThread.run)。"""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return ctypes.windll.winmm.timeBeginPeriod(1) == 0
    except Exception:
        return False


def _win_timer_end(on: bool) -> None:
    if on:
        try:
            import ctypes
            ctypes.windll.winmm.timeEndPeriod(1)
        except Exception:
            pass


class EpisodeRecorder:
    def __init__(self, cameras: dict[str, Camera], follower: Callable[[], ArmState], leader: LeaderArm,
                 writer: EpisodeWriter, clock: Clock, fps: int = 30, max_cam_age_s: float = 0.2,
                 sink: EventSink | None = None, join_timeout_s: float = 5.0,
                 gate: Callable[[], bool] | None = None,
                 frame_check: Callable[[ArmState, ArmState], str | None] | None = None,
                 poll_hz: float | None = None, depth_max_age_s: float = 0.3):
        missing = {CAM_HIGH, CAM_WRIST} - set(cameras)
        if missing:
            raise ContractError(f"EpisodeRecorder: cameras 缺 {sorted(missing)} (需要 '{CAM_HIGH}' 与 '{CAM_WRIST}')")
        if not callable(follower):
            raise ContractError("EpisodeRecorder: follower 必须是只读 callable () -> ArmState (不接受 arm 对象)")
        if int(fps) < 1:
            raise ContractError(f"EpisodeRecorder: fps must be >= 1, got {fps}")
        self._cams = dict(cameras)
        self._follower = follower
        self._leader = leader
        self._writer = writer
        self.clock = clock
        self.fps = int(fps)
        self.poll_hz = auto_poll_hz(writer, self.fps, poll_hz)
        if self.poll_hz < self.fps:
            raise ContractError(f"EpisodeRecorder: poll_hz ({self.poll_hz}) 不能低于 fps ({self.fps})")
        self.dt = 1.0 / self.poll_hz      # 节拍线程周期 (= 1/fps 除非过采样)
        self.max_cam_age_s = float(max_cam_age_s)
        self.sink = sink
        self.join_timeout_s = float(join_timeout_s)
        self.gate = gate
        self.frame_check = frame_check  # (leader, follower) -> 跳过原因 | None (T6 fix round 2: 联动监视)
        # 深度: 写盘器要哪几路 (writer 键 cam_high / cam_wrist -> 本 recorder 的相机名 high / wrist)
        want = tuple(getattr(writer, "depth_cams", ()) or ())
        self._depth_cams = {k: n for k, n in (("cam_high", CAM_HIGH), ("cam_wrist", CAM_WRIST)) if k in want}
        self.depth_max_age_s = float(depth_max_age_s)

        self._state = RecState.IDLE
        self._wlock = threading.RLock()          # 串行化所有 writer 调用 + 单拍
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._stuck = False                     # 节拍线程 join 超时 → 永久拒绝写盘调用
        self._closed = False
        self._orphans_checked = False
        self._save_failed_once = False
        self._reset_episode_counters()

    # ------------------------------------------------------------------ 查询
    @property
    def state(self) -> RecState:
        return self._state

    @property
    def frame_count(self) -> int:
        """已录帧数。过采样时 = cam_high 新帧数 (data_sync 以它为基准对齐 = 转换后的帧数; UI 用它算时长/帧率),
        否则 = 写入拍数 (旧)。"""
        return self._high_frames if self.poll_hz > self.fps else self._frames

    @property
    def tick_count(self) -> int:
        return self._ticks

    @property
    def skip_counts(self) -> dict[str, int]:
        return dict(self._skips)

    @property
    def overrun_ticks(self) -> int:
        return self._overrun

    # ------------------------------------------------------------------ 内部
    def _reset_episode_counters(self) -> None:
        self._last_seq = {CAM_WRIST: None, CAM_HIGH: None}   # = 旧 _last_*_idx = -1 (从未写)
        self._skips: Counter = Counter()
        self._frames = 0
        self._high_frames = 0
        self._ticks = 0
        self._overrun = 0
        self._last_reason: str | None = None
        self._t_begin: float | None = None
        self._save_failed_once = False
        self._depth_counts: Counter = Counter()
        self._last_dseq: dict[str, int | None] = {k: None for k in self._depth_cams}

    def _emit(self, kind: str, data: dict) -> None:
        if self.sink is None:
            return
        try:
            self.sink.emit(LoopEvent(tick=self._ticks, t=self.clock.now(), kind=kind, data=data))
        except Exception as e:   # 事件汇失败不影响采集
            print(f"[EpisodeRecorder] sink.emit({kind}) failed: {e!r}", file=sys.stderr)

    def _set_state(self, s: RecState) -> None:
        if s != self._state:
            old, self._state = self._state, s
            self._emit("collect_state", {"from": old.name, "to": s.name})

    def _skip(self, reason: str, late: bool = False, **data) -> str:
        key = reason
        if reason == SKIP_CAM_DUP:
            if self.poll_hz > self.fps:          # 过采样空拍: 正常, 不发事件不改 _last_reason
                self._skips[SKIP_CAM_DUP_POLL] += 1
                return reason
            if late:
                key = SKIP_CAM_DUP_OVERRUN
        self._skips[key] += 1
        if reason != self._last_reason:
            self._emit("collect_skip", {"reason": reason, **data})
        self._last_reason = reason
        return reason

    def _check_not_stuck(self) -> None:
        if self._stuck:
            raise ContractError("EpisodeRecorder: 录制线程卡死未退出, 本会话不能再 save/discard/start (请重启进程)")
        if self._closed:
            raise ContractError("EpisodeRecorder: closed")

    def _read_cam(self, name: str):
        try:
            return self._cams[name].read()
        except Exception:
            return None

    # ------------------------------------------------------------------ 单拍
    def tick(self, now: float, *, late: bool = False) -> str | None:
        """单拍决策 (= legacy_record_tick, 见模块 docstring); 返回跳过原因或 None (已写一帧)。
        late: 节拍线程传入"本拍开始时已迟到 ≥ 1 dt" (计 overrun_ticks, cam_dup 记到 cam_dup_overrun)。"""
        if self._closed:
            raise ContractError("EpisodeRecorder.tick: closed")
        with self._wlock:
            if self._state != RecState.RECORDING:
                raise ContractError(f"EpisodeRecorder.tick: state {self._state.name}, 需要 RECORDING")
            self._ticks += 1
            if late:
                self._overrun += 1
            if self.gate is not None:
                try:
                    open_ = bool(self.gate())
                except Exception:
                    open_ = False
                if not open_:
                    return self._skip(SKIP_NOT_TELEOP)
            ws = self._read_cam(CAM_WRIST)
            hs = self._read_cam(CAM_HIGH)
            try:
                leader = self._leader.read()
            except Exception:
                leader = None
            try:
                follower = self._follower()
            except Exception:
                follower = None

            if ws is None:
                return self._skip(SKIP_WRIST_MISSING)
            if hs is None:
                return self._skip(SKIP_HIGH_MISSING)
            if leader is None or follower is None:
                return self._skip(SKIP_ARM_MISSING, leader=leader is not None, follower=follower is not None)
            if self.frame_check is not None:
                try:
                    why = self.frame_check(leader.value, follower)
                except Exception as e:  # 检查器出错不杀线程, 也不放行可疑帧
                    why = "frame_check_error"
                    self._emit("write_error", {"error": repr(e), "where": "frame_check"})
                if why:
                    return self._skip(why)
            w_age = now - ws.t_capture
            h_age = now - hs.t_capture
            if w_age > self.max_cam_age_s or h_age > self.max_cam_age_s:
                return self._skip(SKIP_CAM_STALE, wrist_age=float(w_age), high_age=float(h_age))
            w_new = ws.seq != self._last_seq[CAM_WRIST]
            h_new = hs.seq != self._last_seq[CAM_HIGH]
            if not (w_new or h_new):
                return self._skip(SKIP_CAM_DUP, late=late)
            self._last_seq[CAM_WRIST] = ws.seq       # = 旧: add 之前就更新 (add 失败也已消耗)
            self._last_seq[CAM_HIGH] = hs.seq

            try:
                stamps = {"master": float(leader.t_capture), "puppet": float(now),
                          "cam_high": float(hs.t_capture), "cam_wrist": float(ws.t_capture)}
                depth = self._read_depths(now, stamps) if self._depth_cams else {}
                frame = CollectFrame(
                    t=float(now), follower=follower, leader=leader.value,
                    high_rgb=hs.value.rgb, wrist_rgb=ws.value.rgb,
                    stamps=stamps, **depth)
                self._writer.add(frame)
            except FrameRejected as e:
                return self._skip(e.reason, detail=str(e))
            except Exception as e:
                self._emit("write_error", {"error": repr(e)})
                print(f"[EpisodeRecorder add FAIL] {e!r}", file=sys.stderr)
                return self._skip(SKIP_WRITE_ERROR, error=repr(e))
            self._frames += 1
            if h_new:
                self._high_frames += 1
            self._last_reason = None
            return None

    def _read_depths(self, now: float, stamps: dict) -> dict:
        """写盘器要的几路深度 -> {"high_depth": mm, ...} (并往 stamps 填 "cam_high_depth")。读不到 / 太旧 -> 不带。"""
        out = {}
        for key, cam in self._depth_cams.items():
            fn = getattr(self._cams[cam], "read_depth", None)
            try:
                ds = fn() if fn is not None else None
            except Exception:
                ds = None
            if ds is None:
                self._depth_counts[f"{key}_missing"] += 1
                continue
            if now - ds.t_capture > self.depth_max_age_s:
                self._depth_counts[f"{key}_stale"] += 1
                continue
            if ds.seq != self._last_dseq.get(key):
                self._last_dseq[key] = ds.seq
                self._depth_counts[f"{key}_new"] += 1
            out[f"{cam}_depth"] = ds.value.depth_mm
            stamps[f"{key}_depth"] = float(ds.t_capture)
        return out

    def _push_camera_meta(self) -> None:
        """开录前: 深度相机的 camera_meta() (内参 / 序列号) 交给写盘器 (写 config.json)。没有 / 失败 -> 不交。"""
        fn = getattr(self._writer, "set_camera_meta", None)
        if fn is None:
            return
        for key, cam in self._depth_cams.items():
            mf = getattr(self._cams[cam], "camera_meta", None)
            try:
                meta = mf() if mf is not None else None
                if meta:
                    fn(key, meta)
            except Exception as e:
                print(f"[EpisodeRecorder] camera_meta({cam}) 失败: {e!r}", file=sys.stderr)

    # ------------------------------------------------------------------ 节拍线程
    def _run(self, max_ticks: int | None) -> None:
        win = _win_timer_begin()
        try:
            next_t = self.clock.now()
            n = 0
            while not self._stop.is_set() and (max_ticks is None or n < max_ticks):
                now = self.clock.now()
                if now < next_t:
                    self.clock.sleep_until(next_t)
                    continue
                late = (now - next_t) >= self.dt     # 本拍已迟到 ≥ 1 拍 (追赶拍)
                next_t += self.dt
                if now > next_t + self.dt * 5:     # 严重落后 (GC / 抢占) → 跳到 now, 不连发追赶 (= 旧)
                    next_t = now + self.dt
                n += 1
                try:
                    self.tick(now, late=late)
                except Exception as e:                # 永不让节拍线程静默死亡
                    if self._state != RecState.RECORDING:
                        break
                    self._emit("write_error", {"error": repr(e), "where": "tick"})
                    print(f"[EpisodeRecorder tick FAIL] {e!r}", file=sys.stderr)
        finally:
            _win_timer_end(win)

    def _start_thread(self, max_ticks: int | None) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(max_ticks,), name="EpisodeRecorder", daemon=True)
        self._thread.start()

    def _stop_thread(self, timeout_s: float | None = None) -> bool:
        """停节拍线程 (有界 join)。超时 → 标记卡死, SAVE_FAILED, 返回 False (= 旧 _stop_record_thread P1-1)。"""
        t = self._thread
        if t is None:
            return True
        self._stop.set()
        if t is not threading.current_thread():
            t.join(self.join_timeout_s if timeout_s is None else timeout_s)
        if t.is_alive():
            self._stuck = True
            self._set_state(RecState.SAVE_FAILED)
            self._emit("record_thread_stuck", {"timeout_s": self.join_timeout_s if timeout_s is None else timeout_s})
            print("[EpisodeRecorder] record thread join timeout — 本会话不能继续 save/discard, 请重启", file=sys.stderr)
            return False
        self._thread = None
        return True

    def join(self, timeout_s: float | None = None) -> bool:
        """等节拍线程自行结束 (start(max_ticks=N) 用); 返回线程是否已退出。不改状态。"""
        t = self._thread
        if t is None:
            return True
        t.join(timeout_s)
        return not t.is_alive()

    # ------------------------------------------------------------------ 生命周期
    def _check_orphans(self) -> list:
        fn = getattr(self._writer, "orphans", None)
        if fn is None:
            return []
        try:
            orphans = list(fn())
        except Exception as e:
            print(f"[EpisodeRecorder] writer.orphans() failed: {e!r}", file=sys.stderr)
            return []
        if orphans:
            self._emit("orphan_episodes", {"paths": [str(p) for p in orphans]})
            print(f"[EpisodeRecorder WARN] 发现 {len(orphans)} 个孤儿 episode (崩溃残留, 未保存, 未删除): "
                  f"{[str(p) for p in orphans]}", file=sys.stderr)
        return orphans

    def start(self, meta: dict | None = None, *, run_thread: bool = True, max_ticks: int | None = None) -> None:
        """IDLE → 开新 episode (writer.begin) → RECORDING; PAUSED → RECORDING (= resume)。
        run_thread=False: 不起节拍线程, 由调用方手动 tick(now) (测试 / 仿真)。max_ticks: 线程跑 N 拍后自行结束。"""
        self._check_not_stuck()
        with self._wlock:
            if self._state == RecState.PAUSED:
                self._set_state(RecState.RECORDING)
            elif self._state == RecState.IDLE:
                if not self._orphans_checked:
                    self._orphans_checked = True
                    self._check_orphans()
                self._reset_episode_counters()
                m = {"fps": self.fps, "max_cam_age_s": self.max_cam_age_s, **(meta or {})}
                if self.poll_hz != self.fps:
                    m["poll_hz"] = self.poll_hz
                if self._depth_cams:
                    m["depth_cams"] = list(self._depth_cams)
                    m["depth_max_age_s"] = self.depth_max_age_s
                    self._push_camera_meta()
                try:
                    self._writer.begin(m)
                except Exception as e:
                    self._emit("begin_failed", {"error": repr(e)})
                    raise
                self._t_begin = self.clock.now()
                self._set_state(RecState.RECORDING)
            elif self._state == RecState.RECORDING:
                pass
            else:   # SAVING / SAVE_FAILED (= 旧 cannot_start_in_failed_state)
                raise ContractError(f"EpisodeRecorder.start: state {self._state.name}; 先 save 重试或 discard")
        if run_thread:
            self._start_thread(max_ticks)

    def resume(self) -> None:
        if self._state != RecState.PAUSED:
            raise ContractError(f"EpisodeRecorder.resume: state {self._state.name}, 需要 PAUSED")
        self.start()

    def pause(self) -> None:
        """停线程 → PAUSED。线程卡死 (含此前已卡死) → ContractError (= save/discard)。"""
        self._check_not_stuck()
        if self._state != RecState.RECORDING:
            return
        if not self._stop_thread():
            raise ContractError("EpisodeRecorder.pause: 录制线程卡死 (已置 SAVE_FAILED), 请重启进程")
        with self._wlock:
            self._set_state(RecState.PAUSED)

    def _extra(self) -> dict:
        extra = {"skip_counts": dict(self._skips), "frames_written": self._frames, "ticks": self._ticks,
                 "overrun_ticks": self._overrun,
                 "t_begin": self._t_begin, "t_end": self.clock.now()}
        if self.poll_hz > self.fps:
            extra["cam_high_frames"] = self._high_frames
        if self._depth_cams:
            extra["depth_counts"] = dict(self._depth_counts)
        return extra

    def save(self, outcome: str = "success") -> Path:
        """停线程 → writer.end(outcome, extra=跳过计数等) → IDLE。失败 → SAVE_FAILED (可重试/discard)。"""
        self._check_not_stuck()
        if self._state not in (RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED):
            raise ContractError(f"EpisodeRecorder.save: state {self._state.name}")
        if not self._stop_thread():
            raise ContractError("EpisodeRecorder.save: 录制线程卡死, 放弃 save (数据可能不完整)")
        with self._wlock:
            retry = self._state == RecState.SAVE_FAILED
            self._set_state(RecState.SAVING)
            try:
                path = self._writer.end(outcome, extra=self._extra())
            except EmptyEpisodeError as e:
                lost_after_fail = retry and self._save_failed_once
                self._reset_episode_counters()
                self._set_state(RecState.IDLE)
                if lost_after_fail:
                    raise EmptyEpisodeError(
                        f"上次 save 失败后写盘器未保留该 episode (重试时已为空): {e}") from e
                raise
            except CommittedError as e:              # 已保存, 仅侧车失败: 当作已保存, 不提示丢失/重录
                self._emit("episode_saved_sidecar_failed",
                           {"path": str(e.path), "outcome": outcome, "error": str(e), **self._extra()})
                print(f"[EpisodeRecorder WARN] 已保存但侧车写失败: {e}", file=sys.stderr)
                self._emit_writer_warnings()
                self._reset_episode_counters()
                self._set_state(RecState.IDLE)
                raise
            except Exception as e:
                self._save_failed_once = True
                self._set_state(RecState.SAVE_FAILED)
                self._emit("save_failed", {"error": repr(e), "outcome": outcome})
                raise
            self._emit("episode_saved", {"path": str(path), "outcome": outcome, **self._extra()})
            self._emit_writer_warnings()
            self._reset_episode_counters()
            self._set_state(RecState.IDLE)
            return Path(path)

    def discard(self) -> None:
        """停线程 → writer.discard → IDLE。写盘器留下当前 episode 残留 (rmtree 失败) → ContractError。"""
        self._check_not_stuck()
        if self._state == RecState.IDLE:
            return
        if not self._stop_thread():
            raise ContractError("EpisodeRecorder.discard: 录制线程卡死, 放弃 discard")
        with self._wlock:
            before = {str(p) for p in self._safe_orphans()}
            self._writer.discard()
            self._reset_episode_counters()
            self._set_state(RecState.IDLE)
            left = sorted({str(p) for p in self._safe_orphans()} - before)
            if left:
                self._emit("discard_incomplete", {"paths": left})
                raise ContractError(f"EpisodeRecorder.discard: 写盘器未能删除 episode 目录 {left}, "
                                    f"该 index 被卡住 (手动删除或换 start_index 后再录)")

    def _emit_writer_warnings(self) -> None:
        fn = getattr(self._writer, "pop_warnings", None)
        if fn is None:
            return
        try:
            ws = list(fn())
        except Exception:
            return
        for w in ws:
            self._emit("writer_warning", {"message": str(w)})

    def _safe_orphans(self) -> list:
        fn = getattr(self._writer, "orphans", None)
        if fn is None:
            return []
        try:
            return list(fn())
        except Exception:
            return []

    def close(self, timeout_s: float | None = None) -> bool:
        """停节拍线程 (有界 join), 不 save 不 discard (未保存的 episode 留给调用方处置)。返回线程是否干净退出。"""
        if self._closed:
            return not self._stuck
        ok = self._stop_thread(timeout_s)
        if ok and self._state in (RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED):
            self._emit("closed_with_open_episode", {"state": self._state.name, "frames": self._frames})
        self._closed = True
        return ok
