"""默认运动后端: 每帧直接 move_j + 夹爪写。

对标: ros2_control forward_command_controller (目标直通硬件接口, 不插值)。
差异: 写异常不抛, 记入 FaultCounter 并继续 (= 旧 _send_arm_action "跳过此帧"), 连续 N 次由计数器转 HOLD;
      臂与夹爪各自独立 try, 一个失败不影响另一个 (与旧代码一致)。
      执行回执 (D30/D34/D35, control/receipts.py): 同步调用 -> 臂 / 夹爪各自成功就记 written(part)。pyAgxArm 没有
      固件 ack, written 只代表帧已发出。返回值 = **臂**是否写成功 (False -> loop 记 rejected、不 note_sent):
      臂已收到 safe.q 时必须照常 note_sent, 否则 HOLD 冻结的是上一拍目标、SentAware 限速参考落后一拍 (8f 评审 P1);
      夹爪失败只体现为 "没有 gripper written" + fault 计数 (step_result 第 6 条会拦)。
      written 的时刻 (r5, Codex 11-13 ②): 臂 / 夹爪**各自** SDK 调用成功返回之后立刻取 log.clock.now()
      (原先两条都用追加时刻 = 夹爪写完之后, 臂那条偏晚); 到位判定 / 跟踪参考不会用到写完之前的样本。
"""
from __future__ import annotations

from realstack.control.base import FaultSink, motion_registry
from realstack.core.types import JointTarget
from realstack.hw.base import ArmDriver, GripperDriver


@motion_registry.register("movej")
class MoveJBackend:
    def __init__(self, arm: ArmDriver, gripper: GripperDriver | None,
                 gripper_force_n: float, write_faults: FaultSink):
        self.arm = arm
        self.gripper = gripper
        self.force = float(gripper_force_n)
        self.faults = write_faults
        self._started = False
        self._n_targets = 0
        self._receipts = None  # ReceiptLog; None = 不记 (旧行为)

    def bind_receipts(self, log) -> None:
        self._receipts = log

    def start(self) -> None:
        self._started = True

    def stop(self) -> None:
        self._started = False

    def set_target(self, t: JointTarget, ref: int | None = None) -> bool:
        self._n_targets += 1
        errs: list[str] = []
        arm_ok = grip_ok = False
        log = self._receipts
        clock = None if log is None or ref is None else log.clock
        t_arm = t_grip = None
        try:
            self.arm.move_j(t.q)
            arm_ok = True
            if clock is not None:
                t_arm = clock.now()  # 臂 SDK 调用返回之后
        except Exception as e:
            errs.append(f"move_j: {e!r}")
        if self.gripper is not None and t.gripper is not None:
            try:
                self.gripper.write(t.gripper, self.force)
                grip_ok = True
                if clock is not None:
                    t_grip = clock.now()  # 夹爪 SDK 调用返回之后
            except Exception as e:
                errs.append(f"gripper.write: {e!r}")
        if clock is not None:  # 如实按 part 记 (臂成功夹爪失败 -> 只有 arm written)
            if arm_ok:
                log.written(ref, "arm", t=t_arm)
            if grip_ok:
                log.written(ref, "gripper", t=t_grip)
        if errs:  # 每帧至多 fail 一次 (臂+夹爪同帧失败只算一帧)
            self.faults.fail("; ".join(errs))
        else:  # 只有整帧都成功才清零, 避免夹爪成功冲掉臂的连续失败计数
            self.faults.ok()
        return arm_ok

    def status(self) -> dict:
        return {"backend": "movej", "started": self._started, "n_targets": self._n_targets}
