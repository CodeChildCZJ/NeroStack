"""关节阻抗运动后端: 插值出 (p_des, v_des), 每步对 7 个关节逐个 move_mit(kp, kd, t_ff)。

对标: ros2_control 的 joint impedance / MIT-mode 控制器 (如 unitree / mini-cheetah 的 MIT 帧
      T = kp(p_des - p) + kd(v_des - v) + t_ff); SDK 侧 = pyAgxArm nero move_mit (kp∈[0,500], kd∈[-5,5],
      p_des rad, v_des rad/s, t_ff 逐关节组 ±24/±16/±8 N·m)。
差异: 线程 / 插值 / 陈旧检测 / 无跳变恢复全部与 StreamingJSBackend 共用 (见 streaming.py); v_des = 插值段斜率
      (陈旧保持时 = 0, 即纯位置保持 + 阻尼; 限速钳位后 |v_des| <= max_speed); kp/kd/rate_hz 无默认值, 必须上机标定 (TUNING_ON_ROBOT.md);
      配置比 SDK 更严: kp∈(0,500] (kp=0 = 臂变软瘫), kd∈[0,5] (负阻尼 = 注入能量);
      v_des 以真实物理方向传给 SDK —— SDK 内部对 joint != 6 做了 v_des 取反的 bug 补偿, 我们不再重复补偿。
      7 个关节逐个下发, 某关节写异常不中断其余关节 (未收到新帧的关节保持上一帧指令), 整步记一次写故障。
"""
from __future__ import annotations

import numpy as np

from realstack.config.schema import STALE_S_DEFAULT, check_mit_gains
from realstack.control.base import FaultSink, motion_registry
from realstack.control.streaming import _StreamingBase
from realstack.core.clock import Clock
from realstack.hw.base import ArmDriver, GripperDriver


@motion_registry.register("mit")
class MitImpedanceBackend(_StreamingBase):
    NAME = "mit"
    _send_name = "move_mit"

    def __init__(self, arm: ArmDriver, gripper: GripperDriver | None, gripper_force_n: float,
                 write_faults: FaultSink, clock: Clock, rate_hz: float | None, kp=None, kd=None, t_ff=None,
                 stale_s: float = STALE_S_DEFAULT, dt_control: float = 1.0 / 30.0, *, max_speed_rad_s: float,
                 sink=None):
        kp_, kd_, tff_ = check_mit_gains(kp, kd, t_ff)
        super().__init__(arm, gripper, gripper_force_n, write_faults, clock, rate_hz, stale_s, dt_control,
                         max_speed_rad_s=max_speed_rad_s, sink=sink)
        self.kp, self.kd, self.t_ff = kp_, kd_, tff_

    def _send(self, q: np.ndarray, dq: np.ndarray) -> None:
        errs = []
        for j in range(7):
            try:
                self.arm.move_mit(j + 1, float(q[j]), float(dq[j]), self.kp[j], self.kd[j], self.t_ff[j])
            except Exception as e:
                errs.append(f"j{j + 1}: {e!r}")
        if errs:
            raise RuntimeError("; ".join(errs))

    def status(self) -> dict:
        d = super().status()
        d.update(kp=list(self.kp), kd=list(self.kd), t_ff=list(self.t_ff))
        return d
