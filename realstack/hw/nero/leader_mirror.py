"""主臂镜像 (DAgger 方案 A ①, 2026-11-19): 策略执行时主臂受控跟随从臂, 人接管时切回零力拖动 (主臂模式)。

动机 (czj 11-19): 接管前要 7 关节主从对齐 (teleop.align_tol_deg), 手动对位太费劲 -> 让主臂一直跟着从臂 (同型号 NERO,
     有电机), 按 t 时它本来就在从臂姿态, 切成零力拖动就能直接接管。
状态 (只在控制线程里推进, tick() 非阻塞):
  DRAG            主臂模式 (零力拖动, 总线上是主臂控制帧 0x155..); 人可以拖
  TO_CONTROLLED   已发 set_follower_mode (linkage 0xFC "运动输出臂"), 等总线变成关节反馈 0x251.. -> 使能 -> 速度 / J 模式
  TRACKING        受控跟随: 按 track_hz 发 move_j(从臂实测 q) (固件规划 + speed_percent 限速, 不用 move_js —— 大差距
                  时 move_js 会以固件最高速直冲)
  CONVERGE        接管前: 继续 move_j(从臂 q) 直到 max|主-从| < converge_tol (或超时, 超时照样切, 由接管对齐检查兜底)
  TO_DRAG         已发 set_leader_mode, 等总线变回主臂控制帧 -> DRAG
  FAULT           切换超时 / 使能超时 / SDK 异常; 已尽力发 set_leader_mode。只读 last_error。
                  例外 (11-19 上机): TO_DRAG 超时 (发了 set_leader_mode 后主臂 CAN 6 s 一帧都没有, 之后自己恢复) 记为
                  "可恢复": 后台线程不退出, 总线回到主臂控制帧就自动回 DRAG (还在受控帧就每 recover_retry_s 重发
                  set_leader_mode)。卡死 (hung) 的 FAULT 永远不可恢复。TO_DRAG 走到一半还没切回会先重发一次 set_leader_mode。
SDK 细节: 切受控用 set_follower_mode() (模式帧 push=0x02 + linkage 0xFC); 11-19 上机实测 linkage 0x00 (协议写 "无效")
     发了 6 s 总线不变, set_normal_mode() 在 V112 驱动是空操作。set_leader_mode() 没被改写 (0xFA)。切换耗时 / 会不会跳: 上机用
     realstack leader-probe 实测后再定 switch_timeout_s 等参数。
夹爪扳机 (11-19 实测可控: move_gripper_m 1 N, 0.3 s 到位, 误差 ≤0.4 mm): 受控时按 grip_hz 跟从臂夹爪开度 (变化 >0.5 mm
     才发), CONVERGE 也要求夹爪差 < converge_tol_grip_mm。init_effector 失败 -> 只跟关节 (打印一次)。
线程 (11-19 上机: CAN 掉线时某次 SDK 发送不返回, 把整个控制环卡死 0.6 s 后再无事件, 主臂也留在受控):
     start() 后所有主臂 SDK 调用都在 "leader-mirror" 后台线程里做; 控制线程只 step(q, grip) 投递从臂读数 / request_*
     投递请求 / 读 state (属性读)。后台线程单次迭代超过 hang_s 没返回 -> 控制线程直接判 FAULT (FAULT 是终态, 后台线程
     回来后也不能再改状态), 协调器照常 HOLD 从臂; 卡住的线程是 daemon, 不阻塞退出。不 start() = 旧的同步行为 (测试用)。
帧监测: 在主臂 SDK 的 DriverContext 上挂常驻回调, 只记 "最近一次见到关节反馈 / 主臂控制帧" 的时刻 (不解码, 不抢帧)。
     主臂读数 (DAgger 遥操作用) 仍由 CanSniffer(ctx_provider=主臂 SDK) + NeroLeaderArm 给; 受控期间主臂不发控制帧 ->
     NeroLeaderArm 报陈旧 -> hub 本拍记 NaN (不计故障, 策略段主臂读数本来就不是标签)。
对标: RoboCopilot (arXiv 2503.07771) "策略执行时反转主从, 主臂跟随机器人; 接管时降增益"; I3L / JoyLo+ (arXiv 2610.17748)
     "执行时主臂跟踪策略关节目标, 接管时重力补偿"; AgileX piper_sdk MasterSlaveConfig 0xFA / 0x00 角色切换。
差异: 那两者用自制舵机主臂, 毫秒级调增益; 这里只能用厂家固件的角色切换 (秒级, 未实测), 所以接管时从臂先 HOLD,
     主臂收敛 + 切换完成后才交给人 (policy/leader_mirror.py)。
"""
from __future__ import annotations

import math
import threading
from enum import Enum
from typing import Any, Callable

import numpy as np

from realstack.core.clock import Clock
from realstack.core.events import EventSink, LoopEvent
from realstack.hw.nero.sequences import FOLLOWER_FB_IDS, LEADER_CTRL_IDS


class MirrorState(str, Enum):
    DRAG = "drag"
    TO_CONTROLLED = "to_controlled"
    TRACKING = "tracking"
    CONVERGE = "converge"
    TO_DRAG = "to_drag"
    FAULT = "fault"


BUS_FRESH_S = 0.1   # 这么久内见过某类帧 = 总线上 "有" 这类帧


class _BusMonitor:
    """常驻帧回调: 只记最近见到关节反馈 / 主臂控制帧的时刻。回调在 SDK 读线程里跑, 绝不抛。"""

    def __init__(self, ctx, clock: Clock):
        self.ctx, self.clock = ctx, clock
        self._lock = threading.Lock()
        self.last_fb = -math.inf
        self.last_ctrl = -math.inf
        ctx.register_parser_packet_fun(self._cb)

    def _cb(self, msg):
        try:
            a = int(msg.arbitration_id)
            now = self.clock.now()
            with self._lock:
                if a in FOLLOWER_FB_IDS:
                    self.last_fb = now
                elif a in LEADER_CTRL_IDS:
                    self.last_ctrl = now
        except Exception:  # noqa: BLE001
            pass

    def mode(self, fresh_s: float = BUS_FRESH_S) -> str:
        """"controlled" (只有关节反馈) / "leader" (只有主臂控制帧) / "mixed" / "silent"。"""
        now = self.clock.now()
        with self._lock:
            fb, ctrl = now - self.last_fb < fresh_s, now - self.last_ctrl < fresh_s
        return "mixed" if fb and ctrl else "controlled" if fb else "leader" if ctrl else "silent"

    def close(self):
        self.ctx._parser_packet_fun_list = [c for c in self.ctx._parser_packet_fun_list if c != self._cb]  # 绑定方法每次取都是新对象: 用 != 不用 is not


class LeaderMirror:
    def __init__(self, robot, clock: Clock, *, speed_percent: int = 10, track_hz: float = 30.0,
                 converge_tol_deg: float = 1.0, converge_timeout_s: float = 8.0, switch_timeout_s: float = 6.0,
                 enable_timeout_s: float = 5.0, joint_limits_rad=None, sink: EventSink | None = None,
                 say: Callable[[str], None] = print, grip_hz: float = 10.0, grip_force_n: float = 1.0,
                 grip_max_m: float = 0.1, converge_tol_grip_mm: float = 3.0):
        self.robot, self.clock, self.sink, self.say = robot, clock, sink, say
        self.speed_percent = int(speed_percent)
        self.track_period = 1.0 / float(track_hz)
        self.converge_tol = math.radians(converge_tol_deg)
        self.converge_timeout_s, self.switch_timeout_s = float(converge_timeout_s), float(switch_timeout_s)
        self.enable_timeout_s = float(enable_timeout_s)
        self.lim = None if joint_limits_rad is None else np.asarray(joint_limits_rad, dtype=np.float64)
        self.bus = _BusMonitor(robot._ctx, clock)
        self.state = MirrorState.DRAG
        self._since = clock.now()
        self._enabled = False
        self._next_send = -math.inf
        self.last_error: str | None = None
        self.last_converge_err_deg: float | None = None
        self.timings: dict[str, float] = {}
        self.grip_period, self.grip_force_n, self.grip_max_m = 1.0 / float(grip_hz), float(grip_force_n), float(grip_max_m)
        self.converge_tol_grip_m = float(converge_tol_grip_mm) / 1000.0
        self._eff = None             # 当前是否发夹爪 (受控时 = _eff_obj, 拖动 / FAULT 时 None)
        self._eff_obj = None         # SDK effector 只能 init 一次 (再 init 抛 "effector already initialized"; 11-19 上机)
        self._eff_failed = False
        self._next_grip = -math.inf
        self._last_grip_cmd: float | None = None
        self.last_converge_grip_err_mm: float | None = None
        self._threaded = False
        self._th: threading.Thread | None = None
        self._io = threading.Lock()
        self._inp = None
        self._req: str | None = None
        self._busy_since: float | None = None
        self._stop_ev = threading.Event()
        self.hang_s = 1.0
        self.hung = False
        self.recoverable = False     # 当前 FAULT 能否在总线回到主臂模式后自动回 DRAG (只有 TO_DRAG 超时是)
        self.recover_retry_s = 2.0
        self._next_retry = -math.inf
        self._drag_retried = False

    # ---------------------------------------------------------------- 工具
    def _emit(self, kind: str, data: dict):
        if self.sink is not None:
            try:
                self.sink.emit(LoopEvent(tick=-1, t=self.clock.now(), kind=kind, data=data))
            except Exception:  # noqa: BLE001
                pass

    def _go(self, st: MirrorState, **data):
        frm = self.state
        if frm is MirrorState.FAULT and st is not MirrorState.FAULT and not (
                st is MirrorState.DRAG and self.recoverable and not self.hung):
            return              # FAULT 是终态 (卡住的后台线程回来后也不能再改); 唯一例外 = 可恢复 FAULT -> DRAG
        now = self.clock.now()
        self.timings[f"{frm.value}->{st.value}"] = round(now - self._since, 3)
        self.state, self._since = st, now
        self._emit("leader_mirror", {"from": frm.value, "to": st.value, "dt_s": self.timings[f"{frm.value}->{st.value}"],
                                     **data})

    def _fault(self, why: str, recoverable: bool = False):
        self.last_error = why
        self.recoverable = bool(recoverable) and not self.hung
        self._next_retry = self.clock.now() + self.recover_retry_s
        self.say(f"[realstack] !!! 主臂镜像故障: {why} —— 尽力切回主臂模式, 接管请手动对位")
        try:
            self.robot.set_leader_mode()
        except Exception as e:  # noqa: BLE001
            self.last_error = f"{why}; set_leader_mode 失败: {e!r}"
        self._enabled, self._eff = False, None
        self._go(MirrorState.FAULT, error=self.last_error)

    def leader_q(self) -> np.ndarray | None:
        """受控时的主臂关节 (SDK 关节反馈)。主臂模式下由 CanSniffer/NeroLeaderArm 读, 不走这里。"""
        try:
            m = self.robot.get_joint_angles()
        except Exception:  # noqa: BLE001
            return None
        if m is None or getattr(m, "msg", None) is None:
            return None
        q = np.asarray([float(x) for x in m.msg][:7], dtype=np.float64)
        return q if q.shape == (7,) and np.all(np.isfinite(q)) else None

    def _target(self, follower_q) -> list[float]:
        q = np.asarray(follower_q, dtype=np.float64)
        if self.lim is not None:
            q = np.clip(q, self.lim[:, 0], self.lim[:, 1])
        return [float(x) for x in q]

    def _init_gripper(self):
        if self._eff_obj is None and not self._eff_failed:
            try:
                self._eff_obj = self.robot.init_effector(self.robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
            except Exception as e:  # noqa: BLE001
                self._eff_failed = True
                self.say(f"[realstack] 主臂夹爪扳机初始化失败 ({e!r}), 镜像只跟关节")
        self._eff = self._eff_obj      # 交还后再次受控: 复用同一个 effector
        self._next_grip, self._last_grip_cmd = -math.inf, None

    def leader_grip(self) -> float | None:
        if self._eff is None:
            return None
        try:
            s = self._eff.get_gripper_status()
        except Exception:  # noqa: BLE001
            return None
        return None if s is None or getattr(s, "msg", None) is None else float(s.msg.value)

    def _send_grip(self, follower_grip, now: float, force: bool = False):
        if self._eff is None or follower_grip is None or not math.isfinite(float(follower_grip)):
            return
        g = min(max(float(follower_grip), 0.0), self.grip_max_m)
        if not force and (now < self._next_grip or (self._last_grip_cmd is not None and abs(g - self._last_grip_cmd) < 5e-4)):
            return
        self._next_grip, self._last_grip_cmd = now + self.grip_period, g
        self._eff.move_gripper_m(value=g, force=self.grip_force_n)

    def _send(self, follower_q, now: float, force: bool = False):
        if force or now >= self._next_send:
            self._next_send = now + self.track_period
            self.robot.move_j(self._target(follower_q))

    # ---------------------------------------------------------------- 后台线程
    def start(self, period_s: float = 0.01, hang_s: float = 1.0) -> None:
        """之后所有 SDK 调用都在后台线程; 控制线程用 step() / request_*()。"""
        self._threaded, self._period, self.hang_s = True, float(period_s), float(hang_s)
        self._th = threading.Thread(target=self._run, name="leader-mirror", daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop_ev.is_set() and (self.state is not MirrorState.FAULT or (self.recoverable and not self.hung)):
            with self._io:
                inp, req, self._req = self._inp, self._req, None
            self._busy_since = self.clock.now()
            try:
                if req == "track":
                    self._request_track()
                elif req == "drag":
                    self._request_drag()
                if inp is not None:
                    self.tick(*inp)
            except Exception as e:  # noqa: BLE001
                self._fault(f"后台线程: {e!r}")
            finally:
                self._busy_since = None
            self._stop_ev.wait(self._period)

    def step(self, follower_q, follower_grip=None) -> None:
        """控制线程每拍调用: 后台模式 = 投递读数 + 查卡死 (绝不碰 SDK); 同步模式 = tick()。"""
        if not self._threaded:
            self.tick(follower_q, follower_grip)
            return
        with self._io:
            self._inp = (np.array(follower_q, dtype=np.float64), follower_grip)
        since = self._busy_since
        if since is not None and not self.hung and self.clock.now() - since > self.hang_s:
            self.hung = True
            self.recoverable = False
            self.last_error = (f"主臂 SDK 调用 {self.hang_s:g}s 没返回 (状态 {self.state.value}; CAN 掉线?) —— "
                               "主臂可能停在受控模式, 恢复后要切回主臂模式")
            self.say(f"[realstack] !!! 主臂镜像卡死: {self.last_error}")
            self._enabled = False
            self._go(MirrorState.FAULT, error=self.last_error)

    def _post(self, req: str) -> bool:
        with self._io:
            if self._req == req:
                return False         # 同一请求还没被后台线程取走 (控制环下一拍又判了一次): 不重复报
            self._req = req
        return True

    # ---------------------------------------------------------------- 请求 (控制线程)
    def request_track(self) -> bool:
        """DRAG -> TO_CONTROLLED (交还后 / 启动时)。其他状态忽略。后台模式: 只投递, 返回 "会被执行"。"""
        if not self._threaded:
            return self._request_track()
        if self.state is not MirrorState.DRAG:
            return False
        return self._post("track")

    def request_drag(self) -> bool:
        """TRACKING / TO_CONTROLLED -> CONVERGE (先收敛到从臂再切)。后台模式: 只投递。"""
        if not self._threaded:
            return self._request_drag()
        if self.state not in (MirrorState.TRACKING, MirrorState.TO_CONTROLLED):
            return False
        return self._post("drag")

    def _request_track(self) -> bool:
        """DRAG -> TO_CONTROLLED (交还后 / 启动时)。其他状态忽略。"""
        if self.state is not MirrorState.DRAG:
            return False
        try:
            self.robot.set_follower_mode()     # 0xFC; 0x00 = 协议 "无效" (11-19 实测不切)
        except Exception as e:  # noqa: BLE001
            self._fault(f"退出主臂模式失败: {e!r}")
            return False
        self._enabled = False
        self._go(MirrorState.TO_CONTROLLED)
        return True

    def _request_drag(self) -> bool:
        if self.state in (MirrorState.TRACKING, MirrorState.TO_CONTROLLED):
            if self.state is MirrorState.TO_CONTROLLED and not self._enabled:
                return self._to_drag(reason="not_enabled_yet")   # 还没使能: 不用收敛, 直接切回
            self._go(MirrorState.CONVERGE)
            return True
        return False

    def _to_drag(self, reason: str, err_deg: float | None = None) -> bool:
        try:
            self.robot.set_leader_mode()
        except Exception as e:  # noqa: BLE001
            self._fault(f"set_leader_mode 失败: {e!r}")
            return False
        self._enabled, self._eff = False, None
        self._drag_retried = False
        self._go(MirrorState.TO_DRAG, reason=reason, converge_err_deg=err_deg, converge_grip_err_mm=self.last_converge_grip_err_mm)
        return True

    @property
    def drag_ready(self) -> bool:
        return self.state is MirrorState.DRAG and self.bus.mode() == "leader"

    # ---------------------------------------------------------------- 每拍 (控制线程)
    def tick(self, follower_q, follower_grip: float | None = None) -> None:
        now = self.clock.now()
        if self.state is MirrorState.FAULT:
            if self.recoverable and not self.hung:
                self._try_recover(now)
            return
        age = now - self._since
        try:
            if self.state is MirrorState.TO_CONTROLLED:
                if not self._enabled:
                    if self.bus.mode() != "controlled":
                        if age > self.switch_timeout_s:
                            self._fault(f"{self.switch_timeout_s}s 内主臂没退出主臂模式 (总线 {self.bus.mode()}): "
                                        "固件不认 set_follower_mode / linkage 0xFC")
                        return
                    if not self.robot.enable():
                        if age > self.switch_timeout_s + self.enable_timeout_s:
                            self._fault("主臂使能超时")
                        return
                    self._enabled = True
                    self.robot.set_speed_percent(self.speed_percent)
                    self.robot.set_motion_mode(self.robot.OPTIONS.MOTION_MODE.J)
                    self._send(follower_q, now, force=True)
                    self._init_gripper()
                    self._send_grip(follower_grip, now, force=True)
                    self._go(MirrorState.TRACKING)
                return
            if self.state is MirrorState.TRACKING:
                self._send(follower_q, now)
                self._send_grip(follower_grip, now)
                return
            if self.state is MirrorState.CONVERGE:
                self._send(follower_q, now)
                self._send_grip(follower_grip, now)
                q = self.leader_q()
                # 对裁剪后的目标算 (主臂受控有固件上限, 从臂在外时永远收敛不到原值; 剩下的差由接管对齐检查判)
                err = None if q is None else float(np.degrees(np.abs(q - np.asarray(self._target(follower_q))).max()))
                self.last_converge_err_deg = err
                lg = self.leader_grip()
                gerr = None if lg is None or follower_grip is None else abs(lg - min(max(float(follower_grip), 0.0), self.grip_max_m))
                self.last_converge_grip_err_mm = None if gerr is None else round(gerr * 1000, 1)
                grip_ok = gerr is None or gerr < self.converge_tol_grip_m   # 读不到扳机 -> 不卡收敛 (接管对齐检查兜底)
                if err is not None and err < math.degrees(self.converge_tol) and grip_ok:
                    self._to_drag("converged", err)
                elif age > self.converge_timeout_s:
                    self.say(f"[realstack] 主臂 {self.converge_timeout_s}s 没收敛到从臂 (误差 {err} deg), 照样切回拖动; "
                             "接管对齐检查会兜底, 必要时手动对位")
                    self._to_drag("converge_timeout", err)
                return
            if self.state is MirrorState.TO_DRAG:
                mode = self.bus.mode()
                if mode == "leader":
                    self._go(MirrorState.DRAG)
                elif age > self.switch_timeout_s:
                    self._fault(f"{self.switch_timeout_s}s 内主臂没切回主臂模式 (总线 {mode}); 总线恢复后自动回拖动",
                                recoverable=True)
                elif age > self.switch_timeout_s / 2 and not self._drag_retried:
                    self._drag_retried = True            # 11-19: 一次 6 s 全静默; 半程重发一次 (帧丢了也能补上)
                    self.robot.set_leader_mode()
        except Exception as e:  # noqa: BLE001 — SDK 异常 -> FAULT, 不拖垮控制环
            self._fault(f"{self.state.value}: {e!r}")

    def _try_recover(self, now: float) -> None:
        """可恢复 FAULT: 总线回到主臂控制帧 -> DRAG; 还是受控帧 (关节反馈) -> 隔 recover_retry_s 重发 set_leader_mode。"""
        try:
            mode = self.bus.mode()
            if mode == "leader":
                self._go(MirrorState.DRAG, reason="recovered", error=self.last_error)
                self.recoverable = False
                self.say("[realstack] 主臂 CAN 恢复, 已回到零力拖动: 按 t 继续接管 / a 重新自动对齐")
            elif mode != "silent" and now >= self._next_retry:
                self._next_retry = now + self.recover_retry_s
                self.robot.set_leader_mode()
        except Exception:  # noqa: BLE001 — 恢复尝试失败就下次再试, 保持 FAULT
            pass

    def close(self, wait: Callable[[float], None] | None = None) -> bool:
        """退出时尽力切回主臂模式 (主臂留在受控模式会让下次启动的通道识别拒绝)。-> 是否确认切回。
        11-23 czj: Ctrl+C 时主臂还在受控跟随 -> 直接 set_leader_mode 两次都掉进 "CAN 全静默" (断电 + 等 30 s 才回)。
        改走运行中一直好用的接管路径: 后台线程还活着就先 request_drag (CONVERGE: 收敛到从臂最后读数、主臂静止) ->
        TO_DRAG -> DRAG, 等到总线是主臂帧再停线程; 超时 / 卡死才退回旧的直接切。"""
        sleep = wait or (lambda s: self.clock.sleep_until(self.clock.now() + s))
        graceful = (self._threaded and not self.hung and self._th is not None and self._th.is_alive()
                    and self.state in (MirrorState.TRACKING, MirrorState.TO_CONTROLLED, MirrorState.CONVERGE,
                                       MirrorState.TO_DRAG))
        if graceful:
            self.say("[realstack] 退出: 主臂先对齐从臂再切回零力拖动 (几秒, 别动主臂)...")
            if self.state in (MirrorState.TRACKING, MirrorState.TO_CONTROLLED):
                self._post("drag")
            t0 = self.clock.now()
            limit = self.converge_timeout_s + self.switch_timeout_s + 1.0
            while self.clock.now() - t0 < limit and not self.hung:
                if self.state is MirrorState.DRAG and self.bus.mode() == "leader":
                    self.say("[realstack] 主臂已回零力拖动")
                    break
                if self.state is MirrorState.FAULT and not self.recoverable:
                    break
                sleep(0.05)
        self._stop_ev.set()
        if self._th is not None:
            self._th.join(timeout=2.0)
            if self._th.is_alive() or self.hung:
                self.say("[realstack] !!! 主臂镜像线程卡在 SDK 调用里 (CAN 掉线?), 不再尝试切回主臂模式; "
                         "CAN 恢复后主臂可能仍在受控模式, 需要单独切回")
                self.bus.close()
                return False
        ok = self.bus.mode() == "leader" and self.state in (MirrorState.DRAG, MirrorState.FAULT)
        if not ok:
            try:
                self.robot.set_leader_mode()
            except Exception as e:  # noqa: BLE001
                self.say(f"[realstack] 主臂切回主臂模式失败: {e!r}")
            t0 = self.clock.now()
            while self.clock.now() - t0 < self.switch_timeout_s:
                if self.bus.mode() == "leader":
                    ok = True
                    break
                (wait or (lambda s: self.clock.sleep_until(self.clock.now() + s)))(0.05)
        if not ok:
            self.say("[realstack] !!! 主臂可能停在受控模式: 下次启动通道识别会拒绝; 主臂重新上电 / 厂家上位机恢复主臂角色")
        self.bus.close()
        return ok
