"""`realstack collect`: 两种采集模式 (firmware_linkage 只读 / software_teleop 软件遥操) + 控制台按键 episode 生命周期。

对标: experiments/agilex_route/record_b_raw.py (键位 SPACE 开始/暂停 · S 保存进下一条 · BACKSPACE 丢弃 · ESC 退出; 只读
      连接 = robot.connect + init_effector 读从臂夹爪 + CAN 嗅探主从, 不 enable) + nero_data_ui HardwareManager.connect
      (同一只读连接) + LeRobot `lerobot-record --teleop` (软件遥操 leader -> follower 每拍转发, 同时录 episode)。
差异:
  * firmware_linkage (默认): **结构上只读** —— ReadOnlyNero 只有 connect(= NeroSdkArm.connect_readonly: 只
    robot.connect() + 等首批反馈) / init_effector (读从臂夹爪, = 旧 HardwareManager) / release (丢句柄), 没有任何
    enable / move_* / _set_leader_follower_config / disconnect 路径; EpisodeRecorder 只拿读 callable。嗅探器走 sdk_bus
    (挂 SDK 帧回调, 不抢 SDK 的 recv, T2), 主臂 = NeroLeaderArm, 从臂关节 = 嗅探 0x251-0x257 (= 旧 CanStreamer
    follower_snapshot) 且 age > leader.stale_s 视为读不到 (旧代码不查从臂陈旧, 会把冻住的从臂写进 state)。
    teardown = 先 sniffer.stop() 再 HardwareSession 释放 (关相机 + 丢句柄), **永不 disconnect** (红灯; 旧 UI 会
    disconnect, 有意改变, spec §3)。
  * software_teleop: HardwareSession 进入 = BRINGUP_INFER (enable + **关固件联动**); 控制循环 assemble_loop(client=None)
    只有 TeleopSource + HOLD (活动来源 = TELEOP), 每拍主臂读数过安全链 (限位 / 限速) 再 move_j; **启动前对齐检查**
    (关节 teleop.align_tol_deg + 夹爪 align_tol_gripper_mm, 主臂读不到也拒绝), 不通过直接拒绝启动并提示, 不回 home、
    不把从臂挪向主臂。EpisodeRecorder: follower = arm.read() + 夹爪读数 (state = 从臂实测), leader = 主臂 (action);
    RunRecord 照常记录 (meta.collect_mode = software_teleop, extra_leader_* 列)。按键经 CollectKeySource (控制循环的
    干预源) 分发: 采集键给 CollectSession, 其余照 intervention.keymap (h 停 / g 恢复 / x 清故障)。esc ->
    ControlLoop.request_stop()。录制线程的事件经队列由控制循环线程转进 RunRecord (RunRecord 不是线程安全的)。
  * 按键: space 开始 / 暂停 / 继续; s 保存 (worker 线程, 按键循环不阻塞; 保存中其它采集键提示"保存中"); backspace 丢弃
    (同在 worker); esc 退出: 有未保存帧先保存再退 (= record_b_raw "ESC: 保存当前 episode"), 0 帧丢弃; SAVE_FAILED 时
    第一次 esc 只警告, 再按一次才放弃退出 (s 可重试)。Linux 方向键 (ESC [ A 等转义序列) 整串丢弃, 不当 esc。
    Ctrl+C: 未保存的录制中 episode 丢弃 (不自动保存), 退出码 130。
  * 标签语义 (ruling P3-R3): 两种模式 episode 的 action 标签 **都是录制线程读到的原始主臂读数** leader[t]
    (关节 rad -> deg, 夹爪 = **未换算**的主臂夹爪 g), 与 firmware_linkage / 旧采集同约定。software_teleop 实际下发
    的命令是 clip(leader_gripper_scale × g, 夹爪限位) (关节 = 主臂读数再过安全链限速) —— 命令 != 标签 (夹爪刻度
    不是 1 时尤其)。所以 episode meta / 侧车 与 RunRecord meta 都写 collect_mode + leader_gripper_scale
    (+ action_label="leader_raw"), 混训时据此区分。**T7 的 DAgger 导出要"实际下发的动作"时必须取 RunRecord 的
    target_* / safe_* 列, 不能取 extra_leader_* 列** (那是原始主臂读数, 与 episode 标签同口径)。
  * software_teleop 录帧闸门 (TeleopGate, 控制循环每拍喂): 只在上一拍 安全态 RUNNING 且 来源 = teleop 时录帧;
    HOLD / starved / 混合过渡 (resume 重入遥操) / 循环停了 → 跳过 "not_teleop" (单独计数)。混合拍不录: 过渡期从臂
    跟的是插值目标而不是主臂, 标签 = 主臂读数会错。
  * firmware_linkage 录制中联动监视 (LinkageWatch, fix round 2): 连续 linkage_watch_frames 帧 max|主−从| >
    linkage_watch_tol_deg -> 这些帧跳过 "linkage_diverged" + 首次告警 + 事件 + 自动暂停; 触发前 ≤ N−1 帧已写入不回删。
  * firmware_linkage / software_teleop 从臂夹爪守卫 (T8 fix; software_teleop = final fix wave, FollowerGripperGuard): 从臂夹爪读不到的帧拒收 "follower_gripper_missing"
    (不再静默回退主臂 = copycat), 每条 episode 首次醒目告警 + 事件。init_effector 走 init_effector_once (同一 robot 复用句柄)。
  * firmware_linkage 开录前 (space, IDLE) 在 worker 线程连读 15 帧: 全部 max|主−从| 关节差 > collect.linkage_check_tol_deg
    (默认 5°) → 拒绝开录并提示"固件联动看起来是关的, 用 nero_data_ui / 厂家工具重开"。software_teleop 退出时
    醒目提示"固件联动仍关闭"(BRINGUP_INFER 关掉后不自动恢复)。
  * 按键处理里任何异常 (start / pause / save / discard) 只提示 + emit collect_key_error, 不向上抛 (software_teleop
    下按键在控制循环线程里处理, 抛出会杀掉遥操循环)。
  * 上机才能确认 (登记 TUNING_ON_ROBOT, T9): 固件联动关后主臂是否仍发 0x15X 帧 / 软件遥操转发频率 (= control.hz) /
    混合时长 / leader_gripper_scale / 两种模式数据能否混训。
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from realstack.collect.base import CommittedError, EmptyEpisodeError, writer_registry
from realstack.collect.recorder import EpisodeRecorder, RecState
from realstack.config.schema import REPO_ROOT
from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import ConfigError, HardwareError, HardwareReadError
from realstack.core.events import InterventionEvent, LoopEvent
from realstack.control.home import HomeMover
from realstack.core.types import ArmState, JointTarget, Source

KEY_TOGGLE, KEY_SAVE, KEY_DISCARD, KEY_EXIT = "toggle", "save", "discard", "exit"
COLLECT_KEYS = {" ": KEY_TOGGLE, "s": KEY_SAVE, "S": KEY_SAVE, "\x08": KEY_DISCARD, "\x7f": KEY_DISCARD,
                "\x1b": KEY_EXIT}  # = record_b_raw: SPACE / S / BACKSPACE (8, 127) / ESC (27)
BANNER = "  SPACE 开始/暂停   S 保存进下一条   BACKSPACE 丢弃   ESC 保存并退出 (不要的先 BACKSPACE)"
LINKAGE_CHECK_FRAMES = 15  # firmware_linkage 开录前联动检查: 连续这么多帧主从差都超限 -> 拒绝开录
# 录制线程事件里值得打到控制台的 (collect_skip 已是变化沿, 不刷屏)
_SAY_KINDS = {"collect_skip", "save_failed", "orphan_episodes", "writer_warning", "record_thread_stuck",
              "discard_incomplete", "begin_failed", "episode_saved_sidecar_failed", "write_error"}


def _say(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:  # GBK 控制台
        print(msg.encode("ascii", "replace").decode("ascii"), flush=True)


def drop_escape_sequences(keys: list[str]) -> list[str]:
    """Linux cbreak 下方向键 / 功能键 = ESC 开头的转义序列 (ESC [ A / ESC O P ...), 同一批读到; 整串丢弃,
    只有单独的 ESC 才算退出键。"""
    out, i = [], 0
    while i < len(keys):
        k = keys[i]
        if k == "\x1b" and i + 1 < len(keys) and keys[i + 1] in ("[", "O"):
            i += 2
            while i < len(keys) and not (keys[i].isalpha() or keys[i] == "~"):
                i += 1
            i += 1
            continue
        out.append(k)
        i += 1
    return out


# =========================================================================== episode 生命周期 (按键)
class EventRelay:
    """录制线程的事件汇: 选出的类型打到控制台, 全部排队; drain(sink) 由持有真 sink 的线程转发 (RunRecord 非线程安全)。"""

    def __init__(self, say: Callable[[str], None] = _say):
        self.say = say
        self._q: deque = deque()

    def emit(self, ev: LoopEvent) -> None:
        self._q.append(ev)
        if ev.kind in _SAY_KINDS:
            self.say(f"[collect] {ev.kind}: {ev.data}")

    def drain(self, sink=None) -> list[LoopEvent]:
        out = []
        while self._q:
            ev = self._q.popleft()
            out.append(ev)
            if sink is not None:
                sink.emit(ev)
        return out


class CollectSession:
    """按键 -> EpisodeRecorder 生命周期 (见模块 docstring)。save / discard 在 worker 线程, handle() 从不阻塞。"""

    def __init__(self, recorder: EpisodeRecorder, meta: dict, *, outcome: str = "success",
                 say: Callable[[str], None] = _say, max_ticks: int | None = None,
                 pre_start: Callable[[], tuple[bool, str]] | None = None, sink=None):
        self.recorder = recorder
        self.pre_start = pre_start  # 新 episode 开录前检查 (worker 线程里跑); (False, msg) -> 拒绝开录
        self.on_new_episode: Callable[[], None] | None = None  # 新 episode 开录前回调 (如 LinkageWatch.reset)
        self.sink = sink if sink is not None else getattr(recorder, "sink", None)
        self.meta = dict(meta)
        self.outcome = outcome
        self.say = say
        self.max_ticks = max_ticks  # 测试用: 每段录制线程跑 N 拍后自行停 (None = 不限)
        self.saved: list[Path] = []
        self.errors: list[str] = []
        self._job: threading.Thread | None = None
        self._exit = False          # 已请求退出 (等 worker 结束)
        self._exit_armed = False    # SAVE_FAILED 下第一次 esc
        self._lock = threading.Lock()

    # ---- 查询 ----
    @property
    def busy(self) -> bool:
        j = self._job
        return j is not None and j.is_alive()

    @property
    def done(self) -> bool:
        return self._exit and not self.busy

    @property
    def state(self) -> RecState:
        return self.recorder.state

    # ---- worker ----
    def _run_job(self, name: str, fn) -> None:
        def body():
            try:
                fn()
            except Exception as e:  # noqa: BLE001 — worker 不能静默死掉
                self.errors.append(f"{name}: {e!r}")
                self.say(f"[collect] {name} 出错: {e!r}")
        self._job = threading.Thread(target=body, name=f"collect-{name}", daemon=True)
        self._job.start()

    def _save(self) -> None:
        n = self.recorder.frame_count
        self.say(f"[collect] 保存中 ({n} 帧) ...")
        try:
            path = self.recorder.save(self.outcome)
        except EmptyEpisodeError:
            self.say("[collect] 当前为空, 跳过 (已丢弃空 episode)")
            return
        except CommittedError as e:
            self.saved.append(e.path)
            self.say(f"[collect] 已保存但侧车写失败 (数据完整, 不必重录): {e}")
            return
        except Exception as e:  # noqa: BLE001 — SAVE_FAILED, 可 s 重试 / backspace 丢弃
            self.say(f"[collect] !!! 保存失败: {e!r} —— 按 s 重试, 或 backspace 丢弃")
            return
        self.saved.append(path)
        self.say(f"[collect] [SAVED] {path} (已存 {len(self.saved)} 条)")

    def _start_new(self) -> None:
        if self.on_new_episode is not None:
            self.on_new_episode()
        self.recorder.start(self.meta, max_ticks=self.max_ticks)
        self.say(f"[collect] [REC START] episode (collect_mode={self.meta.get('collect_mode')})")

    def _checked_start(self) -> None:
        ok, msg = self.pre_start()
        if not ok:
            self.say(msg)
            if self.sink is not None:
                try:
                    self.sink.emit(LoopEvent(tick=-1, t=self.recorder.clock.now(), kind="collect_start_refused",
                                             data={"reason": msg}))
                except Exception:  # noqa: BLE001
                    pass
            return
        self._start_new()

    def auto_pause(self, reason: str) -> None:
        """按键循环线程调用: 录制中则暂停 (联动监视触发等); 异常只提示。"""
        try:
            with self._lock:
                if not self.busy and self.recorder.state is RecState.RECORDING:
                    self.recorder.pause()
                    self.say(f"[collect] [AUTO PAUSE] {reason} ({self.recorder.frame_count} 帧); "
                             "space 继续 / s 保存 / backspace 丢弃")
        except Exception as e:  # noqa: BLE001
            self._key_error("auto_pause", e)

    def _discard(self) -> None:
        self.recorder.discard()
        self.say("[collect] [DISCARD] 已丢弃当前 episode")

    # ---- 按键 ----
    def handle_keys(self, keys) -> None:
        for k in drop_escape_sequences(list(keys)):
            self.handle(k)

    def _key_error(self, act: str, e: BaseException) -> None:
        self.say(f"[collect] !!! 按键 {act} 处理失败 (继续运行): {e!r}")
        if self.sink is not None:
            try:
                self.sink.emit(LoopEvent(tick=-1, t=self.recorder.clock.now(), kind="collect_key_error",
                                         data={"action": act, "error": repr(e)}))
            except Exception:  # noqa: BLE001
                pass

    def handle(self, key: str) -> bool:
        """处理一个按键; 返回是否是采集键 (非采集键原样留给调用方)。任何异常只提示 + 事件, 绝不向上抛
        (software_teleop 下按键在控制循环线程里处理, 抛出去会杀掉遥操循环)。"""
        act = COLLECT_KEYS.get(key)
        if act is None:
            return False
        try:
            self._handle(act)
        except Exception as e:  # noqa: BLE001
            self._key_error(act, e)
        return True

    def _handle(self, act: str) -> None:
        with self._lock:
            if self.busy:
                if act == KEY_EXIT:
                    self._exit = True
                    self.say("[collect] 保存/丢弃/开录检查进行中, 完成后退出")
                else:
                    self.say("[collect] 保存/丢弃/开录检查进行中, 稍候")
                return
            st = self.recorder.state
            if act == KEY_TOGGLE:
                self._toggle(st)
            elif act == KEY_SAVE:
                if st in (RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED):
                    self._run_job("save", self._save)
                else:
                    self.say("[collect] [SAVE] 当前为空, 跳过")
            elif act == KEY_DISCARD:
                if st is RecState.IDLE:
                    self.say("[collect] 无 episode 可丢弃")
                else:
                    self._run_job("discard", self._discard)
            elif act == KEY_EXIT:
                self._request_exit(st)

    def _toggle(self, st: RecState) -> None:
        r = self.recorder
        if st is RecState.IDLE:
            if self.pre_start is not None:
                self._run_job("start", self._checked_start)
            else:
                self._start_new()
        elif st is RecState.RECORDING:
            r.pause()
            self.say(f"[collect] [REC PAUSE] {r.frame_count} 帧")
        elif st is RecState.PAUSED:
            r.start(max_ticks=self.max_ticks)
            self.say("[collect] [REC RESUME]")
        else:  # SAVE_FAILED
            self.say("[collect] 上次保存失败: 按 s 重试保存, 或 backspace 丢弃后再开始")

    def _request_exit(self, st: RecState) -> None:
        if st is RecState.SAVE_FAILED and not self._exit_armed:
            self._exit_armed = True
            self.say("[collect] !!! 有保存失败的 episode 未存下: 按 s 重试; 再按一次 esc 放弃并退出")
            return
        self._exit = True
        if st in (RecState.RECORDING, RecState.PAUSED):
            if self.recorder.frame_count > 0:
                self.say("[collect] [quit] 保存当前 episode 后退出")
                self._run_job("save", self._save)
            else:
                self._run_job("discard", self._discard)

    def wait(self, timeout_s: float | None = None) -> bool:
        j = self._job
        if j is not None:
            j.join(timeout_s)
        return not self.busy

    def close(self) -> None:
        """等 worker 结束 (保存不能半途丢), 录制中/暂停的 episode 丢弃 (Ctrl+C 路径), 关录制器。"""
        if self.busy:
            self.say("[collect] 等待保存完成 ...")
            self.wait()
        st = self.recorder.state
        if st in (RecState.RECORDING, RecState.PAUSED):
            try:
                self.recorder.discard()
                self.say("[collect] 未保存的 episode 已丢弃")
            except Exception as e:  # noqa: BLE001
                self.say(f"[collect] 丢弃未保存 episode 失败: {e!r}")
        elif st is RecState.SAVE_FAILED:
            self.errors.append("exit with an unsaved (save failed) episode")
            self.say("[collect] !!! 退出时仍有保存失败的 episode (未保存)")
        self.recorder.close()


class CollectKeySource:
    """software_teleop 的干预源: 采集键 -> CollectSession, 其余按 keymap 转 InterventionEvent (= 键盘干预源);
    每次 poll 顺带把录制线程排队的事件转进控制循环的 sink; 会话请求退出 -> on_done() (= loop.request_stop)。"""

    def __init__(self, reader, keymap: dict, clock: Clock, session: CollectSession | None = None,
                 relay: EventRelay | None = None, sink=None, on_done: Callable[[], None] | None = None):
        self.reader = reader
        self.keymap = keymap
        self.clock = clock
        self.session = session
        self.relay = relay
        self.sink = sink
        self.on_done = on_done

    def poll(self) -> list[InterventionEvent]:
        t = self.clock.now()
        out = []
        for k in drop_escape_sequences(list(self.reader.read_available())):
            if self.session is not None and self.session.handle(k):
                continue
            hit = self.keymap.get(k)
            out.append(InterventionEvent(t=t, key=k, action="unmapped") if hit is None else
                       InterventionEvent(t=t, key=k, action=hit[0], data=dict(hit[1])))
        if self.relay is not None:
            self.relay.drain(self.sink)
        if self.session is not None and self.session.done and self.on_done is not None:
            self.on_done()
        return out

    def close(self) -> None:
        c = getattr(self.reader, "close", None)
        if c:
            c()


# =========================================================================== firmware_linkage (只读)
class ReadOnlyNero:
    """firmware_linkage 的 NERO 适配: 只有 connect (只读) / release / 读接口; 无任何写路径 (见模块 docstring)。"""

    def __init__(self, hw_cfg, clock: Clock, sdk_factory: Callable | None = None, say=_say):
        from realstack.hw.nero.sdk_arm import NeroSdkArm
        self._sdk = NeroSdkArm(hw_cfg, sdk_factory=sdk_factory, clock=clock)
        self._eff = None
        self.say = say

    @property
    def robot(self):  # ctx_from_sdk(arm) 用: arm.robot._ctx
        return self._sdk.robot

    def connect(self) -> None:
        self._sdk.connect_readonly()  # 只 robot.connect() + 等 1 s 首批反馈; 不 enable / 不改联动
        robot = self._sdk.robot
        try:  # = 旧 HardwareManager: 夹爪句柄只读 get_gripper_status, 主从态下无需 enable
            from realstack.hw.nero.sequences import init_effector_once
            self._eff = init_effector_once(robot)   # T8 fix: 同一 robot 重连时复用句柄 (SDK 只许 init 一次)
        except Exception as e:  # noqa: BLE001 — 连接不失败, 但 firmware_linkage 录制会拒收这些帧 (FollowerGripperGuard)
            self._eff = None
            self.say(f"[collect WARN] init_effector 失败, 从臂夹爪读不到 (录制将拒收帧, 不回退主臂): {e!r}")

    def release(self) -> None:
        self._eff = None
        self._sdk.release()  # 只丢引用, 不 disconnect

    def read_gripper(self) -> float | None:
        """从臂夹爪实测 (m); 读不到 None (= 旧 get_follower_gripper_mm 返回 None)。"""
        eff = self._eff
        if eff is None:
            return None
        try:
            gs = eff.get_gripper_status()
            if gs is not None and getattr(gs, "msg", None) is not None:
                return float(gs.msg.value)
        except Exception:  # noqa: BLE001
            return None
        return None


def _default_cameras(profile, clock: Clock) -> dict:
    """直连 opencv 或常驻相机服务, 按 hardware.camera_source (hw/cameras/factory.py)。"""
    from realstack.hw.cameras.factory import make_cameras
    return make_cameras(profile.hardware, clock)


class LinkageRig:
    """firmware_linkage 硬件: 只读 NERO + sdk_bus 嗅探器 + 主臂 + 相机。with 进入 = 连接 + 开相机 + 挂嗅探;
    退出 = 先 sniffer.stop() 再释放会话 (关相机 + 丢句柄, 不 disconnect)。"""

    def __init__(self, profile, clock: Clock, sdk_factory: Callable | None = None, cameras: dict | None = None):
        from realstack.hw.session import HardwareSession
        hw = profile.hardware
        if not hw.leader.enabled:
            raise ConfigError("firmware_linkage 需要 hardware.leader.enabled=true (主臂读数 = action)")
        if hw.leader.source != "sdk_bus":
            raise ConfigError("firmware_linkage 需要 hardware.leader.source=sdk_bus (SDK 已占 USB-CAN, "
                              "standalone 会再开同一设备)")
        self.profile = profile
        self.clock = clock
        self.stale_s = float(hw.leader.stale_s)
        self.nero = ReadOnlyNero(hw, clock, sdk_factory)
        self.cameras = cameras if cameras is not None else _default_cameras(profile, clock)
        self.session = HardwareSession(self.nero, None, self.cameras, can_key=(hw.can_interface, hw.can_channel))
        self.sniffer = None
        self.leader = None

    def __enter__(self):
        from realstack.hw.nero.can_sniffer import NeroLeaderArm, make_sniffer
        self.session.__enter__()
        try:
            self.sniffer = make_sniffer(self.profile.hardware, self.clock, arm=self.nero)
            self.sniffer.start()
            self.leader = NeroLeaderArm(self.sniffer, stale_s=self.stale_s)
        except BaseException:
            self.session.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, *exc):
        try:
            if self.sniffer is not None:
                self.sniffer.stop()
        finally:
            self.session.__exit__(*exc)
        return False

    def linkage_check(self, tol_deg: float, n: int = 15, fps: int = 30) -> tuple[bool, str]:
        """开录前确认固件联动真开着 (见模块级 linkage_check)。"""
        return linkage_check(self.leader, self.follower, self.clock, tol_deg, n, fps)

    def follower(self) -> ArmState:
        """从臂实测: 关节 = 嗅探 0x251-0x257 (age > stale_s / 从未收齐 -> HardwareReadError), 夹爪 = SDK 读数 (或 None)。"""
        st = self.sniffer.follower()
        if st is None:
            raise HardwareReadError("从臂关节帧从未收齐 (0x251-0x257)")
        age = self.sniffer.age("follower")
        if age > self.stale_s:
            raise HardwareReadError(f"从臂关节读数陈旧: age={age * 1000:.0f} ms")
        return ArmState(q=np.asarray(st.value.q, np.float64), gripper=self.nero.read_gripper(), status={})


# =========================================================================== software_teleop
def check_alignment(teleop_source, snap, profile) -> tuple[bool, str]:
    """启动前主从对齐 (关节 + 夹爪, = 仲裁器接管检查的同一口径与容差); -> (是否通过, 给操作员的提示)。"""
    t = profile.teleop
    try:
        lq = np.asarray(teleop_source.read().q, np.float64)
        gerr = float(teleop_source.gripper_error(snap))
    except HardwareError as e:
        return False, (f"[collect] 拒绝启动 software_teleop: 主臂读不到 ({e}); 检查主臂上电 / CAN 线 / "
                       "固件联动关闭后主臂是否仍发帧")
    lq = clip_to_limits(lq, profile)  # 从臂物理上到不了限位外 -> 比较安全链实际会下发的目标
    d = np.abs(lq - np.asarray(snap.arm.value.q, np.float64))
    j = int(np.argmax(d))
    err_deg = math.degrees(float(d[j]))
    bad = []
    if not err_deg <= t.align_tol_deg:
        bad.append(f"关节 j{j + 1} 主从差 {err_deg:.1f}° > 容差 {t.align_tol_deg}°")
    if math.isnan(gerr):
        bad.append("夹爪读数缺失 (主臂或从臂夹爪读不到)")
    elif not gerr * 1000.0 <= t.align_tol_gripper_mm:
        bad.append(f"夹爪主从差 {gerr * 1000.0:.1f} mm > 容差 {t.align_tol_gripper_mm} mm")
    if bad:
        per = " ".join(f"j{i + 1}={math.degrees(x):+.1f}" for i, x in enumerate(lq - snap.arm.value.q))
        return False, ("[collect] 拒绝启动 software_teleop: 主从未对齐 —— " + "; ".join(bad)
                       + f"\n[collect]   主臂-从臂 (deg): {per}"
                       + "\n[collect]   请先把主臂摆到从臂当前姿态附近 (从臂不会自动移动), 再重新启动")
    return True, f"[collect] 主从对齐 OK (最大关节差 {err_deg:.2f}°, 夹爪差 {gerr * 1000.0:.1f} mm)"


def clip_to_limits(q, profile) -> np.ndarray:
    """主臂关节 -> 裁到安全链关节限位 (= SafetyChain JointLimitClip 同一张表)。"""
    from realstack.config.calib import load_joint_limits
    L = load_joint_limits(profile.safety.joint_limits_file)
    return np.clip(np.asarray(q, np.float64), L[:, 0], L[:, 1])


def approach_leader(teleop_source, arm, gripper, profile, clock: Clock,
                    say: Callable[[str], None] = _say) -> tuple[bool, str]:
    """启动前从臂慢速移到主臂姿态 (teleop.approach_*): 目标 = 主臂读数裁限位 + 夹爪 target_gripper (刻度 + 限位)。
    对标: lerobot_robot_nero_dual 连接时 follower 以低 speed_percent 移到 leader 当前姿态。
    差异: 差距超 approach_max_deg 拒绝 (不做大范围自动运动); 期间临时降 speed_percent, 结束恢复 profile 值;
          到位判据 = HomeMover 逐轴读数 (tol 1.5°); 调用方之后必须重设安全链基线 (从臂已移动)。"""
    t = profile.teleop
    try:
        a = teleop_source.read()
    except HardwareError as e:
        return False, f"[collect] 慢速对齐: 主臂读不到 ({e})"
    target = clip_to_limits(a.q, profile)
    cur = np.asarray(arm.read().q, np.float64)
    gap = float(np.degrees(np.max(np.abs(target - cur))))
    if gap > t.approach_max_deg:
        return False, (f"[collect] 慢速对齐: 主从最大关节差 {gap:.1f}° > approach_max_deg {t.approach_max_deg}°, "
                       "不自动移动 (请先把主臂大致摆到从臂附近)")
    g = teleop_source.target_gripper(a.gripper)
    say(f"[collect] 慢速对齐: 从臂以 speed {t.approach_speed_percent}% 移到主臂姿态 (最大差 {gap:.1f}°), "
         "期间请保持主臂不动 ...")
    setp = getattr(arm, "set_speed_percent", None)
    if setp is not None:
        setp(int(t.approach_speed_percent))
    try:
        res = HomeMover(arm, gripper, profile.hardware.gripper_force_n, clock, tol_rad=math.radians(1.5),
                        timeout_s=t.approach_timeout_s).go(target, g)
    finally:
        if setp is not None:
            setp(int(profile.hardware.speed_percent))
    if not res.reached:
        return False, f"[collect] 慢速对齐未到位 (最大误差 {math.degrees(res.max_err_rad):.1f}°, 超时 {t.approach_timeout_s}s)"
    gmsg = _wait_gripper(gripper, g, t, clock)
    return True, f"[collect] 慢速对齐完成 (关节残差 {math.degrees(res.max_err_rad):.2f}°{gmsg})"


GRIP_WAIT_S = 5.0        # 夹爪跟到目标的最长等待
GRIP_STALL_S = 0.6       # 这么久读数变化 < 0.5 mm 视为停住 (夹着东西 / 机械到头)


def _wait_gripper(gripper, g_target, t, clock: Clock) -> str:
    """关节到位后再等夹爪到目标 (上机 2026-11-10: 关节差小 (4.9°) 时 HomeMover 先返回, 夹爪还在从 0 张向 99 mm,
    随后对齐检查报夹爪差 11.7 mm 拒绝启动)。到 align_tol_gripper_mm 一半以内 / 停住 / 超时就返回 (不抛, 由对齐检查判)。"""
    if gripper is None or g_target is None:
        return ""
    tol = t.align_tol_gripper_mm / 2000.0
    deadline = clock.now() + GRIP_WAIT_S
    last_g, last_move = None, clock.now()
    g = None
    while True:
        try:
            g = float(gripper.read())
        except Exception:  # noqa: BLE001 — 读不到: 交给对齐检查 (FollowerGripperGuard 口径)
            return ", 夹爪读不到"
        now = clock.now()
        if abs(g - g_target) <= tol:
            return f", 夹爪差 {abs(g - g_target) * 1000:.1f} mm"
        if last_g is None or abs(g - last_g) > 0.0005:
            last_g, last_move = g, now
        elif now - last_move >= GRIP_STALL_S:
            return f", 夹爪停在 {g * 1000:.1f} mm (目标 {g_target * 1000:.1f})"
        if now >= deadline:
            return f", 夹爪等待超时 ({g * 1000:.1f} / 目标 {g_target * 1000:.1f} mm)"
        clock.sleep_until(now + 0.05)


def follower_reader(arm, gripper) -> Callable[[], ArmState]:
    """software_teleop 的 EpisodeRecorder follower: arm.read() + 夹爪读数 (读不到 -> None; 该帧被
    FollowerGripperGuard 拒收 "follower_gripper_missing", 不写盘 —— 不让写盘器回退主臂夹爪 = 不 copycat)。"""
    def read() -> ArmState:
        st = arm.read()
        g = None
        if gripper is not None:
            try:
                g = float(gripper.read())
            except HardwareError:
                g = None
        return ArmState(q=np.asarray(st.q, np.float64), gripper=g, status={})
    return read


# =========================================================================== 组装
def resolve_dataset_dir(profile, override: str | Path | None = None) -> Path:
    if override is None and profile.collect is None:
        raise ConfigError(f"profile {profile.name} 没有 collect 段 (用 collect_linkage / collect_software)")
    d = Path(override if override is not None else profile.collect.dataset_dir)
    return d if d.is_absolute() else (REPO_ROOT / d).resolve()


def collect_fps(profile) -> int:
    """数据集帧率: collect.fps, 未给则 control.hz (旧行为)。"""
    c = profile.collect
    return int(c.fps) if c is not None and c.fps is not None else int(round(profile.control.hz))


WRITER_FORMAT = {"lerobot16": "lerobot", "agilex_raw8": "agilex_raw"}


def dataset_format(path) -> str:
    """数据集目录格式: "missing" / "empty" / "lerobot" (meta/info.json) / "agilex_raw" (episode_<n>/arm 或侧车) / "other"。"""
    p = Path(path)
    if not p.exists():
        return "missing"
    if (p / "meta" / "info.json").exists():
        return "lerobot"
    from realstack.collect.writers.agilex_raw import SIDECAR
    if (p / SIDECAR).exists() or any((d / "arm").is_dir() for d in p.glob("episode_*")):
        return "agilex_raw"
    return "empty" if not any(p.iterdir()) else "other"


def check_dataset_format(writer: str, dataset_dir) -> None:
    """写盘器与目录已有格式不符 -> ConfigError (11-11: 默认改 B 格式后, 防止 B 写进旧 A 目录 / 反之)。"""
    want = WRITER_FORMAT.get(writer)
    have = dataset_format(dataset_dir)
    if want is None or have in ("missing", "empty", "other", want):
        return
    names = {"lerobot": "A 格式 (LeRobot, lerobot16)", "agilex_raw": "B 格式 (AgileX 原始, agilex_raw8)"}
    raise ConfigError(f"数据集目录 {dataset_dir} 已是 {names[have]}, 当前写盘器是 {names[want]}: "
                      f"不能混写, 请换一个空目录或对应格式的目录")


def build_writer(profile, dataset_dir: Path):
    """按 collect.writer 建写盘器 (lerobot16: 图像尺寸取 high/wrist 相机配置, 两者须一致; agilex_raw8: 默认接着已有 episode)。
    建之前核对目录已有格式 (check_dataset_format)。"""
    import realstack.collect.writers  # noqa: F401  注册 lerobot16 / agilex_raw8
    c = profile.collect
    check_dataset_format(c.writer, dataset_dir)
    fps = collect_fps(profile)
    dep = profile.hardware.depth
    depth_cams = tuple(f"cam_{n}" for n in dep.cameras) if dep.enabled else ()
    if depth_cams and c.writer != "agilex_raw8":
        raise ConfigError(f"hardware.depth.enabled=true 只支持 collect.writer=agilex_raw8 (B 格式), 现在是 {c.writer}")
    if c.writer == "lerobot16":
        cams = {cc.name: cc for cc in profile.hardware.cameras}
        hi, wr = cams.get("high"), cams.get("wrist")
        if hi is None or wr is None:
            raise ConfigError("lerobot16 需要 high 与 wrist 两路相机")
        if (hi.height, hi.width) != (wr.height, wr.width):
            raise ConfigError(f"lerobot16 两路相机分辨率须一致: high {hi.width}x{hi.height} vs wrist {wr.width}x{wr.height}")
        return writer_registry.create("lerobot16", dataset_dir=dataset_dir, task=c.task, fps=fps,
                                      cam_h=hi.height, cam_w=hi.width)
    if c.writer == "agilex_raw8":
        from realstack.collect.writers.agilex_raw import next_free_index
        start = c.start_index if c.start_index is not None else next_free_index(dataset_dir)
        extra = {"depth_cams": depth_cams} if depth_cams else {}  # 不开深度 = 旧调用原样
        return writer_registry.create("agilex_raw8", out_dir=dataset_dir, start_index=start,
                                      grip_open_mm=c.grip_open_mm, grip_closed_mm=c.grip_closed_mm, **extra)
    return writer_registry.create(c.writer, dataset_dir=dataset_dir, task=c.task, fps=fps)


def _close_writer(writer, say=_say) -> None:
    try:
        info = writer.finalize()
        say(f"[collect] 写盘器收尾: {info}")
    except Exception as e:  # noqa: BLE001
        say(f"[collect] 写盘器 finalize 失败: {e!r}")
    close = getattr(writer, "close", None)
    if close is not None:
        try:
            close()
        except Exception as e:  # noqa: BLE001
            say(f"[collect] 写盘器 close 失败: {e!r}")


@dataclass
class CollectFactories:
    """可注入工厂 (测试用); 缺省 = 真硬件。"""
    clock: Clock | None = None
    keys: object | None = None                 # KeyReader (read_available / close); 缺省 ConsoleKeyReader
    sdk_factory: Callable | None = None        # firmware_linkage: NeroSdkArm sdk_factory (假 SDK)
    cameras: Callable | None = None            # firmware_linkage: (profile, clock) -> {name: Camera}
    session: Callable | None = None            # software_teleop: (profile, clock) -> HardwareSession
    leader: Callable | None = None             # software_teleop: (profile, arm, clock) -> (LeaderArm, sniffer|None)
    writer: Callable | None = None             # (profile, dataset_dir) -> EpisodeWriter
    on_session: Callable | None = None         # 测试钩子: (CollectSession) -> None
    episode_max_ticks: int | None = None       # 测试: 每段录制 N 拍后自停
    poll_s: float = 0.02                       # firmware_linkage 按键轮询周期


def _label_meta(profile, mode: str) -> dict:
    """标签语义元数据 (ruling P3-R3): 混训时据此区分两种采集模式 / 主臂夹爪刻度。"""
    return {"collect_mode": mode, "leader_gripper_scale": float(profile.teleop.leader_gripper_scale)}


def _meta(profile, mode: str, extra: dict | None = None) -> dict:
    return {**_label_meta(profile, mode), "profile": profile.name, "writer": profile.collect.writer,
            "task": profile.collect.task, "action_label": "leader_raw", **(extra or {})}


def run_linkage(profile, dataset_dir: Path, f: CollectFactories) -> int:
    clock = f.clock or MonotonicClock()
    reader = f.keys
    if reader is None:
        from realstack.flywheel.keyboard import ConsoleKeyReader
        reader = ConsoleKeyReader()
    rig = LinkageRig(profile, clock, sdk_factory=f.sdk_factory,
                     cameras=f.cameras(profile, clock) if f.cameras else None)
    relay = EventRelay()
    sess = writer = None
    rc = 0
    fps = collect_fps(profile)
    try:
        with rig:
            # 写盘器在连上之后才建 (连接失败不留空数据集目录, T6 fix)
            writer = (f.writer or build_writer)(profile, dataset_dir)
            c = profile.collect
            watch = LinkageWatch(c.linkage_watch_tol_deg, c.linkage_watch_frames, sink=relay, clock=clock)
            grip_guard = FollowerGripperGuard(sink=relay, clock=clock)
            rec = EpisodeRecorder(rig.cameras, rig.follower, rig.leader, writer, clock, fps=fps, sink=relay,
                                  frame_check=chain_frame_checks(watch, grip_guard),
                                  depth_max_age_s=profile.hardware.depth.max_age_s)
            tol = c.linkage_check_tol_deg
            sess = CollectSession(rec, _meta(profile, "firmware_linkage"), max_ticks=f.episode_max_ticks,
                                  pre_start=lambda: rig.linkage_check(tol, LINKAGE_CHECK_FRAMES, fps), sink=relay)
            sess.on_new_episode = lambda: (watch.reset(), grip_guard.reset())
            if f.on_session:
                f.on_session(sess)
            _say("=" * 60 + f"\n[collect] firmware_linkage (只读, 不 enable / 不改联动) -> {dataset_dir}\n"
                 + BANNER + "\n" + "=" * 60)
            try:
                last = clock.now()
                while not sess.done:
                    sess.handle_keys(reader.read_available())
                    if watch.take_pause_request():
                        sess.auto_pause("从臂没跟主臂 (linkage_diverged)")
                    relay.drain()
                    if sess.done:
                        break
                    now = clock.now()
                    if sess.state is RecState.RECORDING and now - last >= 2.0:
                        last = now
                        _say(f"[collect] [REC] {rec.frame_count} 帧 skip={rec.skip_counts}")
                    clock.sleep_until(now + f.poll_s)
            except KeyboardInterrupt:
                _say("\n[collect] Ctrl+C")
                rc = 130
            finally:
                sess.close()
                relay.drain()
    finally:
        close = getattr(reader, "close", None)
        if close:
            close()
        if writer is not None:
            _close_writer(writer)
    if sess is not None:
        _say(f"[collect] 结束: 保存 {len(sess.saved)} 条 episode")
        if sess.errors and rc == 0:
            rc = 1
    return rc


def linkage_check(leader, follower: Callable[[], ArmState], clock: Clock, tol_deg: float, n: int = 15,
                  fps: int = 30) -> tuple[bool, str]:
    """开录前确认固件联动真开着: 连读 n 帧 (间隔 1/fps; n=1 = 读嗅探器缓存一次, 不阻塞), 只要有一帧
    max|主臂−从臂| (关节) <= tol_deg 即通过; n 帧全超限 (或全读不到) -> 拒绝开录 (联动关着时主臂动、从臂不跟,
    录下来 state/action 毫无关系)。leader: LeaderArm (read() -> Stamped[ArmState]); follower: () -> ArmState。"""
    worst, reads = 0.0, 0
    for i in range(int(n)):
        if i:
            clock.sleep_until(clock.now() + 1.0 / fps)
        try:
            lq = np.asarray(leader.read().value.q, np.float64)
            fq = np.asarray(follower().q, np.float64)
        except HardwareError:
            continue
        reads += 1
        err = math.degrees(float(np.max(np.abs(lq - fq))))
        if err <= tol_deg:
            return True, f"[collect] 固件联动检查 OK (主从差 {err:.2f}°)"
        worst = max(worst, err)
    if reads == 0:
        return False, (f"[collect] !!! 拒绝开录: 连续 {n} 帧主臂或从臂读数不可用 (检查主臂上电 / CAN)")
    return False, (f"[collect] !!! 拒绝开录: 连续 {n} 帧主从关节差都 > {tol_deg}° (最大 {worst:.1f}°) —— "
                   "看起来固件主从联动是关着的 (例如跑过 software_teleop / realstack run 之后)。"
                   "请先用 nero_data_ui 或厂家工具重新开启固件联动, 再开始录制")


REASON_FOLLOWER_GRIPPER_MISSING = "follower_gripper_missing"


class FollowerGripperGuard:
    """firmware_linkage 的从臂夹爪守卫 (T8 fix, EpisodeRecorder.frame_check, 录制线程调用)。

    旧采集读不到从臂夹爪时 state.grip 静默回退主臂夹爪 -> state.grip == action.grip = v7 copycat (causal confusion)。
    这里选**拒收**: follower.gripper is None 的帧跳过 "follower_gripper_missing" (计入 skip_counts), 每个 episode
    第一次出现时控制台醒目告警 + emit "follower_gripper_missing" 事件。写盘器自身的回退规则不改 (与旧写盘器逐字段 parity)。"""

    def __init__(self, sink=None, say=_say, clock: Clock | None = None):
        self.sink = sink
        self.say = say
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        self.warned = False

    def __call__(self, leader: ArmState, follower: ArmState) -> str | None:
        if follower.gripper is not None:
            return None
        if not self.warned:
            self.warned = True
            self.say("[collect] !!!!!!!! 从臂夹爪读不到 (init_effector 失败 / SDK 无反馈): 这些帧不写入, "
                     "否则 state 夹爪 = 主臂夹爪 (copycat) —— 检查从臂夹爪连接 / 重启后再录")
            if self.sink is not None:
                try:
                    t = self.clock.now() if self.clock is not None else 0.0
                    self.sink.emit(LoopEvent(tick=-1, t=t, kind=REASON_FOLLOWER_GRIPPER_MISSING, data={}))
                except Exception:  # noqa: BLE001
                    pass
        return REASON_FOLLOWER_GRIPPER_MISSING


def chain_frame_checks(*checks) -> Callable[[ArmState, ArmState], str | None]:
    """依次调用 frame_check, 返回第一个非空跳过原因 (每个都调到, 有状态的检查 (LinkageWatch) 计数不被短路)。"""
    def check(leader: ArmState, follower: ArmState) -> str | None:
        why = None
        for c in checks:
            r = c(leader, follower)
            if why is None and r:
                why = r
        return why
    return check


class LinkageWatch:
    """firmware_linkage 录制中的联动监视 (T6 fix round 2; EpisodeRecorder.frame_check, 在录制线程调用)。

    开录前检查 (linkage_check) 抓不住"联动关着但主从恰好对齐静止"(例如刚跑完 collect_software): 开录后操作员一拖
    主臂、从臂不跟, 整条 episode 作废。这里逐帧算 max|主−从| (关节): 连续 n 帧 > tol_deg -> 从第 n 帧起这些帧跳过
    "linkage_diverged" (直到回到容差内), 本 episode 首次触发时打醒目告警 + emit linkage_diverged 事件 + 请求自动暂停
    (pause 由按键循环线程执行: 录制线程不能 join 自己)。**触发前的 ≤ n−1 帧 (发散初期) 已经写进 episode, 不回删**
    —— 操作员看到告警应 backspace 丢弃本条。正常联动下快速拖动从臂滞后约 ≤ 8°, tol 默认 15° 留余量。"""

    def __init__(self, tol_deg: float, n: int, sink=None, say=_say, clock: Clock | None = None):
        self.tol = float(tol_deg)
        self.n = int(n)
        self.sink = sink
        self.say = say
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        """新 episode 开录时调用。"""
        self.run = 0
        self.triggered = False
        self._pause_evt = threading.Event()     # 录制线程置位, 按键循环线程取走 (Event = 原子, 不丢请求)
        self.max_err = 0.0

    def __call__(self, leader: ArmState, follower: ArmState) -> str | None:
        err = math.degrees(float(np.max(np.abs(np.asarray(leader.q) - np.asarray(follower.q)))))
        if err <= self.tol:
            self.run = 0
            self.triggered = False              # 回到容差内即重新上膛: 同一 episode 第二次发散也告警 + 暂停
            return None
        self.run += 1
        self.max_err = max(self.max_err, err)
        if self.run < self.n:
            return None
        if not self.triggered:
            self.triggered = True
            self._pause_evt.set()
            self.say("[collect] !!!!!!!! 从臂没跟主臂: 固件联动可能关着 !!!!!!!! "
                     f"(连续 {self.n} 帧主从差 > {self.tol}°, 最大 {err:.1f}°) —— 已自动暂停; "
                     "本条建议 BACKSPACE 丢弃, 用 nero_data_ui / 厂家工具重开联动后再录")
            if self.sink is not None:
                try:
                    t = self.clock.now() if self.clock is not None else 0.0
                    self.sink.emit(LoopEvent(tick=-1, t=t, kind="linkage_diverged",
                                             data={"err_deg": err, "tol_deg": self.tol, "frames": self.n}))
                except Exception:  # noqa: BLE001
                    pass
        return "linkage_diverged"

    @property
    def pause_requested(self) -> bool:
        return self._pause_evt.is_set()

    def take_pause_request(self) -> bool:
        if self._pause_evt.is_set():
            self._pause_evt.clear()
            return True
        return False


class TeleopGate:
    """software_teleop 录帧闸门, 由控制循环每拍喂 (GatedTickLog.log_tick)。只在上一拍 安全态 RUNNING 且 来源 =
    teleop (主臂正被逐拍转发) 时放行。**混合拍 (blend, resume 重入遥操的过渡) 不放行**: 过渡期下发的是 from 与主臂
    的插值, 从臂没在跟主臂, 标签 action = 主臂读数 与实际命令不符; HOLD / starved / FAULT 同理。最后一次喂食超过
    max_age_s (控制循环停了 / 卡了) 也关。"""

    def __init__(self, clock: Clock, max_age_s: float = 0.2):
        self.clock = clock
        self.max_age_s = float(max_age_s)
        self._open = False
        self._t = None

    def update(self, rec) -> None:
        self._open = rec.source == Source.TELEOP.value and rec.safety_mode == "RUNNING"
        self._t = self.clock.now()

    def __call__(self) -> bool:
        return self._open and self._t is not None and (self.clock.now() - self._t) <= self.max_age_s


class GatedTickLog:
    """RunRecord 代理: log_tick 先喂 TeleopGate 再转发; 其余属性 / 方法 (emit / add_frame / close / dir) 原样转发。"""

    def __init__(self, inner, gate: TeleopGate):
        self._inner = inner
        self._gate = gate

    def log_tick(self, rec) -> None:
        self._gate.update(rec)
        self._inner.log_tick(rec)

    def __getattr__(self, name):
        return getattr(self._inner, name)


LINKAGE_STILL_OFF = ("[collect] !!!!!!!! 固件联动仍关闭 (主臂在单独总线上) !!!!!!!!\n"
                     "[collect] software_teleop = 主臂单独 USB-CAN, 两条总线不相连, 退出后从臂不会跟主臂走。\n"
                     "[collect] 要回到 firmware_linkage 采集 (nero_data_ui): 把主臂 CAN 线改接回从臂总线 (共总线 = 固件联动);\n"
                     "[collect] 接回的瞬间从臂会跳到主臂姿态, 先把两臂摆近; 推理前再拔掉主臂。")


class SoftwareTeleopRig:
    """software_teleop 硬件 + 控制循环 (CLI run_software 与 nero_data_ui 的 realstack 后端共用, 不各写一份)。

    open(record, intervention): HardwareSession 进入 (= BRINGUP_INFER: 通道自动识别 + 总线身份核对 + enable + 关联动)
      -> 主臂 (build_leader, standalone 自开总线) -> assemble_loop(client=None, home=False, probe=False); record 经
      GatedTickLog 喂 TeleopGate (self.gate: 只在 RUNNING + teleop 拍放行录帧)。失败时自己收拾 (close) 再抛。
    align(say): 启动前对齐检查; 不通过且 teleop.approach_on_start -> 慢速对齐 (从臂移到主臂) + 重设安全链基线 + 再查;
      -> (是否可以开始转发, 最后一条提示)。必须紧挨 loop.run (检查与开始转发之间不留时间让主臂走开)。
    close(): 先 sniffer.stop() 再离开会话 (关相机 + arm.release, **从不 disconnect**); 幂等。
    entered: 会话是否进入过 (BRINGUP_INFER 已关联动 -> 调用方据此提示 LINKAGE_STILL_OFF)。"""

    def __init__(self, profile, clock: Clock, *, session_factory: Callable | None = None,
                 leader_factory: Callable | None = None):
        from realstack.hw.session import HardwareSession
        if not profile.teleop.enabled:
            raise ConfigError("software_teleop 需要 teleop.enabled=true")
        self.profile = profile
        self.clock = clock
        self._leader_factory = leader_factory
        self.session = (session_factory(profile, clock) if session_factory
                        else HardwareSession.from_profile(profile, False, clock))  # __enter__ = BRINGUP_INFER (关联动)
        self.gate = TeleopGate(clock)
        self.record = None
        self.entered = False
        self._in_session = False
        self.leader = self.sniffer = self.loop = None

    def open(self, record, intervention) -> "SoftwareTeleopRig":
        from realstack.apps.run import assemble_loop, build_leader
        self.record = record
        self.session.__enter__()
        self.entered = self._in_session = True
        try:
            self.leader, self.sniffer = (self._leader_factory or build_leader)(self.profile, self.session.arm,
                                                                               self.clock)
            if self.leader is None:
                raise ConfigError("software_teleop 需要 hardware.leader.enabled=true")
            s = self.session
            self.loop = assemble_loop(self.profile, arm=s.arm, gripper=s.gripper, cameras=s.cameras,
                                      client=None, clock=self.clock, record=GatedTickLog(record, self.gate),
                                      intervention=intervention, probe=False, home=False,
                                      leader=self.leader)  # 不回 home: 从臂不自动动
        except BaseException:
            self.close()
            raise
        return self

    @property
    def safety_mode(self) -> str | None:
        return self.loop.parts.safety_state.mode.value if self.loop is not None else None

    def align(self, say: Callable[[str], None] = _say) -> tuple[bool, str]:
        loop, profile, clock = self.loop, self.profile, self.clock
        tsrc = loop.parts.arbiter.sources[Source.TELEOP]
        ok, msg = check_alignment(tsrc, loop.parts.hub.snapshot(-1), profile)
        if not ok and profile.teleop.approach_on_start:
            say(msg.split("\n")[0].replace("拒绝启动 software_teleop: ", "未对齐, 尝试慢速对齐: "))
            moved, amsg = approach_leader(tsrc, self.session.arm, self.session.gripper, profile, clock, say=say)
            say(amsg)
            if moved:  # 从臂已移动: 安全链基线重设到新位姿 (否则首拍限速会往旧位姿拉)
                snap = loop.parts.hub.snapshot(-1)
                loop.parts.safety.reset(JointTarget(q=snap.arm.value.q, gripper=snap.arm.value.gripper))
                if self.record is not None:
                    self.record.emit(LoopEvent(tick=-1, t=clock.now(), kind="teleop_approach",
                                               data={"q": [float(x) for x in snap.arm.value.q]}))
            ok, msg = check_alignment(tsrc, loop.parts.hub.snapshot(-1), profile)
        say(msg)
        return ok, msg

    def close(self) -> None:
        sn, self.sniffer = self.sniffer, None
        try:
            if sn is not None:  # 先停嗅探器再离开会话 (arm.release)
                sn.stop()
        finally:
            if self._in_session:
                self._in_session = False
                self.session.__exit__(None, None, None)


def run_software(profile, dataset_dir: Path, f: CollectFactories, tag: str = "collect_software",
                 max_steps: int | None = None) -> int:
    from realstack.apps.run import video_fps
    from realstack.config.loader import profile_snapshot
    from realstack.eval.record import RunRecord

    clock = f.clock or MonotonicClock()
    if not profile.teleop.enabled:
        raise ConfigError("software_teleop 需要 teleop.enabled=true")
    reader = f.keys
    if reader is None:
        from realstack.flywheel.keyboard import ConsoleKeyReader
        reader = ConsoleKeyReader()
    rig = SoftwareTeleopRig(profile, clock, session_factory=f.session, leader_factory=f.leader)
    record = RunRecord(profile.logging.root, tag, profile_snapshot(profile), video=profile.logging.video,
                       fps=video_fps(profile), clock=clock, extra_meta=_label_meta(profile, "software_teleop"))
    _say(f"[collect] RunRecord 目录: {record.dir}")
    relay = EventRelay()
    keysrc = CollectKeySource(reader, profile.intervention.keymap, clock, relay=relay, sink=record)
    sess = writer = None
    rc = 0
    try:
        rig.open(record, keysrc)
        try:
            session, leader, loop = rig.session, rig.leader, rig.loop
            writer = (f.writer or build_writer)(profile, dataset_dir)
            grip_guard = FollowerGripperGuard(sink=relay, clock=clock)  # final fix wave: 防 copycat
            rec = EpisodeRecorder(session.cameras, follower_reader(session.arm, session.gripper), leader,
                                  writer, clock, fps=collect_fps(profile), sink=relay, gate=rig.gate,
                                  frame_check=grip_guard, depth_max_age_s=profile.hardware.depth.max_age_s)
            sess = CollectSession(rec, _meta(profile, "software_teleop", {"run_dir": str(record.dir)}),
                                  max_ticks=f.episode_max_ticks, sink=relay)
            sess.on_new_episode = grip_guard.reset
            keysrc.session, keysrc.on_done = sess, loop.request_stop
            if f.on_session:
                f.on_session(sess)
            ok, msg = rig.align(_say)  # 对齐检查紧挨 loop.run
            if not ok:
                sess.close()
                record.close("refused", msg)
                return 3
            _say("=" * 60 + f"\n[collect] software_teleop (主臂单独总线, 经安全链转发) -> {dataset_dir}\n"
                 + BANNER + "   (h 停 / g 恢复 / x 清故障)\n" + "=" * 60)
            try:
                status = loop.run(max_steps=max_steps)
            finally:
                sess.close()
                relay.drain(None)
            _say(f"[collect] 控制循环结束: {status}")
            rc = 0 if status == "ok" else 1
        finally:  # 先停嗅探器再离开会话 (arm.release)
            rig.close()
    except KeyboardInterrupt:
        record.close("interrupted")
        _say("[collect] 被中断")
        rc = 130
    except BaseException as e:
        record.close("error", repr(e))
        raise
    finally:
        keysrc.close()
        if writer is not None:
            _close_writer(writer)
        if rig.entered:  # BRINGUP_INFER 已关联动
            _say(LINKAGE_STILL_OFF)
    if sess is not None:
        _say(f"[collect] 结束: 保存 {len(sess.saved)} 条 episode")
        if sess.errors and rc == 0:
            rc = 1
    return rc


def collect_main(argv: list[str], factories: CollectFactories | None = None) -> int:
    from realstack.config.loader import load_profile

    ap = argparse.ArgumentParser(prog="realstack collect",
                                 description="采集: firmware_linkage (只读) / software_teleop (软件遥操) + 控制台按键")
    from realstack.config.loader import DEFAULT_PROFILE
    ap.add_argument("--profile", default=DEFAULT_PROFILE,
                    help=f"默认 {DEFAULT_PROFILE} | collect_software | collect_linkage | yaml 路径")
    ap.add_argument("--dataset-dir", default=None, help="覆盖 collect.dataset_dir (相对路径按仓库根)")
    ap.add_argument("--tag", default=None, help="software_teleop 的 RunRecord 标签 (默认 collect_software)")
    ap.add_argument("--max-steps", type=int, default=None, help="software_teleop: 最多跑多少拍 (缺省按 esc 停)")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V",
                    help="点路径覆盖 profile, 如 --set collect.writer=agilex_raw8")
    a = ap.parse_args(argv)
    profile = load_profile(a.profile, [kv for grp in a.overrides for kv in grp])
    if profile.collect is None:
        raise ConfigError(f"profile {profile.name} 没有 collect 段 (用 collect_linkage / collect_software)")
    f = factories or CollectFactories()
    dataset_dir = resolve_dataset_dir(profile, a.dataset_dir)
    _say(f"[collect] profile={profile.name} mode={profile.collect.mode} writer={profile.collect.writer} "
         f"dataset={dataset_dir}")
    if profile.collect.mode == "firmware_linkage":
        return run_linkage(profile, dataset_dir, f)
    return run_software(profile, dataset_dir, f, tag=a.tag or "collect_software", max_steps=a.max_steps)
