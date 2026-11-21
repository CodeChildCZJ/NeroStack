"""回 home: 逐关节 move_cpv 发出, 再按逐轴读数判到位。

对标: ros2_control JointTrajectoryController 的 goal tolerance 检查 (逐关节 |q - q_goal| < tol, 超 goal_time 则失败)。
差异: 到位只看 arm.read() 的逐轴读数, 不看 arm_status/回包 TIMEOUT (旧 _recover 的 TIMEOUT 是假报警);
      send_only() 保留旧 reset 行为 (发完不等), ref profile 用以保持 parity。
      go() 等待中对"未到位且没在动"的关节每 RESEND_S 重发一次 move_cpv (2026-11-11 上机: gravity-check 到 p01 时
      j6 一动没动 20° 超时, 其余 6 轴到位 = 单帧 cpv 丢失; 11-10 UI 对齐 60 s 全臂不动同类)。在动的关节不重发
      (不打断固件规划)。对标 ros2_control 硬件接口每周期重复写 command (单帧丢失自愈)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from realstack.core.clock import Clock
from realstack.hw.base import ArmDriver, GripperDriver

POLL_S = 0.1
RESEND_S = 0.5          # 未到位且停住的关节, 每这么久重发一次 cpv
STALL_RAD = math.radians(0.2)  # RESEND_S 内移动不足此值 = 没在动
GRIP_TOL_M = 0.002      # 夹爪到位容差 2 mm
GRIP_STALL_M = 0.0005   # RESEND_S 内动不到 0.5 mm = 停住
GRIP_MOVED_M = 0.001    # 比起始只差 1 mm 以内 = 根本没动过 (指令丢了), 重发
GRIP_MAX_RESEND = 3
GRIP_TIMEOUT_S = 4.0
GRIP_FIRST_READ_S = 1.5


@dataclass(frozen=True)
class HomeResult:
    reached: bool
    max_err_rad: float
    per_joint_err: np.ndarray


def read_gripper_wait(gripper, clock: Clock, timeout_s: float = GRIP_FIRST_READ_S) -> float | None:
    """连上后夹爪状态帧要过一会才到 (11-11 上机: init_effector 后立刻读 = get_gripper_status 返回 None;
    以前开相机的 ~6 s 把它盖住了)。等到第一帧或超时 (返回 None)。"""
    deadline = clock.now() + timeout_s
    while True:
        try:
            return float(gripper.read())
        except Exception:
            if clock.now() >= deadline:
                return None
            clock.sleep_until(min(clock.now() + 0.05, deadline))


class HomeMover:
    def __init__(self, arm: ArmDriver, gripper: GripperDriver | None, force_n: float, clock: Clock,
                 tol_rad: float = math.radians(1.0), timeout_s: float = 20.0):
        self.arm = arm
        self.gripper = gripper
        self.force = float(force_n)
        self.clock = clock
        self.tol = tol_rad
        self.timeout = timeout_s

    def send_only(self, q, g) -> None:
        """= 旧 reset: j1..j7 move_cpv, 再夹爪, 不等待; 单次写失败不中断其余。"""
        for j in range(1, 8):
            try:
                self.arm.move_cpv(j, float(q[j - 1]))
            except Exception:
                pass
        if self.gripper is not None and g is not None:
            try:
                self.gripper.write(float(g), self.force)
            except Exception:
                pass

    def send_only_gripper(self, g) -> None:
        try:
            self.gripper.write(float(g), self.force)
        except Exception:
            pass

    def settle_gripper(self, g, w_start: float | None) -> tuple[str, float | None]:
        """夹爪单发后核对 (2026-11-11 上机: home 偶发夹爪不闭 = 单帧夹爪指令丢失, 旧版只发一次从不读回)。
        -> (状态, 读回宽度 m): reached 到位 / blocked 动过但被挡住停了 (夹着东西, 正常) /
        no_move 重发 GRIP_MAX_RESEND 次仍一动没动 / timeout / unreadable。不影响关节到位判定。"""
        if self.gripper is None or g is None:
            return "none", None
        g = float(g)
        deadline = self.clock.now() + GRIP_TIMEOUT_S
        last_w, last_check, resends, w = None, self.clock.now(), 0, None
        self.grip_resends = 0
        while True:
            try:
                w = float(self.gripper.read())
            except Exception:
                w = None
            if w is not None:
                if abs(w - g) < GRIP_TOL_M:
                    return "reached", w
                if last_w is None:
                    last_w = w
                elif self.clock.now() - last_check >= RESEND_S:
                    if abs(w - last_w) < GRIP_STALL_M:  # 停住了
                        never_moved = w_start is not None and abs(w - w_start) < GRIP_MOVED_M
                        if not never_moved:
                            return "blocked", w
                        if resends >= GRIP_MAX_RESEND:
                            return "no_move", w
                        try:
                            self.gripper.write(g, self.force)
                        except Exception:
                            pass
                        resends += 1
                        self.grip_resends = resends
                    last_w, last_check = w, self.clock.now()
            now = self.clock.now()
            if now >= deadline:
                return ("timeout" if w is not None else "unreadable"), w
            self.clock.sleep_until(min(now + POLL_S, deadline))

    def go(self, q_home, g_home) -> HomeResult:
        q_home = np.asarray(q_home, dtype=np.float64)
        res = self._go_joints(q_home, g_home)
        self.grip_status = self.settle_gripper(g_home, self._w_start)
        return res

    def go_release(self, q_home, g_home, g_open: float) -> HomeResult:
        """先张开夹爪 (放下手里的东西) -> 关节回 home (夹爪保持张开) -> 到位后再闭到 g_home。
        2026-11-11 czj: run 结束常夹着方块/海绵, 旧 go() 关节和夹爪一起发, 回 home 时夹着东西走、到 home 再夹死。
        最终状态与 go() 相同 (SAFE_HOME + 夹爪 g_home); open_status / grip_status 分别记张开与闭合的核对结果。"""
        q_home = np.asarray(q_home, dtype=np.float64)
        self.open_status = ("none", None)
        if self.gripper is None or g_home is None:
            return self.go(q_home, g_home)
        w0 = read_gripper_wait(self.gripper, self.clock)
        self.send_only_gripper(g_open)
        self.open_status = self.settle_gripper(g_open, w0)
        res = self._go_joints(q_home, g_open)
        self.send_only_gripper(g_home)
        self.grip_status = self.settle_gripper(g_home, read_gripper_wait(self.gripper, self.clock))
        return res

    def _go_joints(self, q_home, g_home) -> HomeResult:
        self._w_start = None
        if self.gripper is not None and g_home is not None:
            self._w_start = read_gripper_wait(self.gripper, self.clock)
        self.send_only(q_home, g_home)
        deadline = self.clock.now() + self.timeout
        err = np.full(7, np.inf)
        last_q, last_check = None, self.clock.now()
        self.resends = 0
        while True:
            try:
                q = np.asarray(self.arm.read().q, dtype=np.float64)
                err = np.abs(q - q_home)
                if bool(np.all(err < self.tol)):
                    return HomeResult(True, float(err.max()), err)
                if last_q is None:
                    last_q = q
                elif self.clock.now() - last_check >= RESEND_S:
                    stalled = (err >= self.tol) & (np.abs(q - last_q) < STALL_RAD)
                    for j in np.flatnonzero(stalled):
                        try:
                            self.arm.move_cpv(int(j) + 1, float(q_home[j]))
                            self.resends += 1
                        except Exception:
                            pass
                    last_q, last_check = q, self.clock.now()
            except Exception:
                pass  # 读失败 = 本轮无读数, 沿用上次误差
            now = self.clock.now()
            if now >= deadline:
                return HomeResult(False, float(err.max()), err)
            self.clock.sleep_until(min(now + POLL_S, deadline))
