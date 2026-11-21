"""NERO 命名启动序列: BRINGUP_INFER (推理上机) / BRINGUP_RECOVER (故障恢复)。

对标: ros2_control 硬件生命周期 on_configure/on_activate 的"命名转换" + 旧 vla/nero_env.py:285-345 与
     vla/_recover.py:60-90 的调用顺序 (逐项照抄, 含 sleep)。
差异: INFER 唯一行为差异在故障路径 (spec §9.1): linkage / speed / motion mode / init_effector 失败(含返回 None)
     旧代码只 print 警告, 这里抛 HardwareError。RECOVER (R9, 救援工具) 与旧 _recover.py 同容忍度: 各步失败只
     警告并继续, enable 异常继续轮询, 超时返回 False 不抛 (成功由事后逐轴读数判)。sleep 经注入 Clock, 便于用 FakeClock 测 5s enable 超时。
     run 多收一个可选 clock; BRINGUP_INFER.run 返回 init_effector 得到的夹爪句柄 (供驱动保存)。
     init_effector_once (Plan 3 T8 fix): pyAgxArm 的 init_effector 每个 robot 实例只能调一次 (第二次
     RuntimeError "effector already initialized", arm_driver_abstract.py:163); 同一 robot 再次连接 (重连 / 部分失败后
     重试) 时复用已建的 robot._effector, 否则从臂夹爪读不到 → 写盘器回退主臂 = copycat。所有 realstack 路径都经它取句柄。
"""
from __future__ import annotations

import sys
from typing import Any

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import HardwareError

ENABLE_TIMEOUT_S = 5.0


def init_effector_once(robot) -> Any:
    """AGX 夹爪句柄: robot 尚未 init_effector → 调一次; 已初始化 (pyAgxArm 实例属性 _effector_kind / _effector,
    arm_driver_abstract.py:51-52) → 复用 robot._effector (同为 AGX 夹爪才复用, 否则 HardwareError)。
    只看实例 __dict__ (不走 getattr): 测试替身常有"未知属性 = 禁止调用"的 __getattr__。"""
    d = getattr(robot, "__dict__", None) or {}
    kind = d.get("_effector_kind")
    if kind is None:
        return robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    want = str(robot.OPTIONS.EFFECTOR.AGX_GRIPPER).strip().lower()
    eff = d.get("_effector")
    if eff is None or str(kind).strip().lower() != want:
        raise HardwareError(f"robot 已初始化末端 {kind!r} (句柄 {eff!r}), 不是 AGX 夹爪; 需新建 SDK 实例")
    return eff


def _sleep(clock: Clock, dt: float) -> None:
    clock.sleep_until(clock.now() + dt)


FOLLOWER_FB_IDS = range(0x251, 0x258)          # 从臂关节反馈
LEADER_CTRL_IDS = (0x155, 0x156, 0x157, 0x158, 0x159, 0x170)  # 主臂 leader 模式推的关节/夹爪控制帧
BUS_CHECK_WINDOW_S = 0.3


def check_bus_identity(robot, clock: Clock, window_s: float = BUS_CHECK_WINDOW_S) -> dict:
    """使能前核对"这根总线上是不是从臂、且没有主臂" (2026-11-10 上机实测加):
    - 无从臂反馈 0x251-0x257 -> HardwareError: channel 多半接错了 (Windows agx_cando 按枚举序编号, 重插会换;
      两个适配器时可能连到了主臂那根);
    - 有主臂控制帧 0x155-0x159/0x170 -> HardwareError: 主臂在从臂总线上, 其控制帧从臂直接执行, 与软件下发抢控制
      (固件 V112+ 从臂侧关联动无效)。推理 / 回 home / recover 前必须拔主臂或改接单独适配器。
    经 SDK DriverContext 帧回调计数 (不另开 recv, 不抢 SDK 帧), 用后整表换新摘除。无 _ctx (测试替身) -> 跳过。"""
    ctx = (getattr(robot, "__dict__", None) or {}).get("_ctx")
    if ctx is None or not hasattr(ctx, "register_parser_packet_fun") or not hasattr(ctx, "_parser_packet_fun_list"):
        return {"skipped": True}
    counts = {"follower": 0, "leader": 0, "other": 0}

    def cb(msg):
        try:
            a = int(msg.arbitration_id)
            k = "follower" if a in FOLLOWER_FB_IDS else "leader" if a in LEADER_CTRL_IDS else "other"
            counts[k] += 1
        except Exception:  # noqa: BLE001 — 绝不向 SDK 读线程抛
            pass
    ctx.register_parser_packet_fun(cb)
    try:
        _sleep(clock, window_s)
    finally:
        ctx._parser_packet_fun_list = [c for c in ctx._parser_packet_fun_list if c is not cb]
    if counts["leader"] > 0:
        raise HardwareError(
            f"从臂总线上有主臂控制帧 ({counts['leader']} 帧/{window_s}s): 主臂在这根总线上会直接驱动从臂, 与软件下发"
            "抢控制。拔掉主臂 / 断电, 或把主臂接到单独 USB-CAN (hardware.leader.can_channel)。")
    if counts["follower"] == 0:
        raise HardwareError(
            f"这根总线 ({window_s}s 内 {sum(counts.values())} 帧) 没有从臂关节反馈 0x251-0x257: hardware.can_channel 多半"
            "接错 (两个适配器时可能是主臂那根; Windows 通道号按枚举序, 重插会变)。先跑 python -m realstack.apps.can_enum 看哪个是从臂。")
    return counts


def _step(what: str, fn):
    try:
        return fn()
    except HardwareError:
        raise
    except Exception as e:
        raise HardwareError(f"{what} 失败: {e!r}") from e


def _disable_linkage(robot, clock: Clock) -> None:
    # v112 的 set_normal_mode() 是 NO-OP; 必须调下层 _set_leader_follower_config 才真发 0x470
    def f():
        robot.set_normal_mode()
        robot._set_leader_follower_config(linkage_config=0x00)
        _sleep(clock, 0.05)
    _step("_set_leader_follower_config(0x00)", f)


class BRINGUP_INFER:
    @staticmethod
    def run(robot, cfg, clock: Clock | None = None) -> Any:
        """返回 init_effector 得到的夹爪句柄。"""
        clock = clock or MonotonicClock()
        _step("connect", robot.connect)
        check_bus_identity(robot, clock)  # 使能前: 是从臂总线且无主臂
        deadline = clock.now() + ENABLE_TIMEOUT_S
        while not _step("enable", robot.enable):
            _step("set_normal_mode", robot.set_normal_mode)
            if clock.now() > deadline:
                raise HardwareError(
                    "NERO enable 5s 超时. 检查: 1) NERO 绿灯 2) 不在急停 3) 关节没贴限位 4) Web UI 没占控制权")
            _sleep(clock, 0.01)
        _disable_linkage(robot, clock)
        _step("set_speed_percent", lambda: robot.set_speed_percent(cfg.speed_percent))
        _step("set_motion_mode", lambda: robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.J))
        eff = _step("init_effector", lambda: init_effector_once(robot))
        if eff is None:
            raise HardwareError("init_effector 返回 None")
        return eff


def _warn(msg: str) -> None:
    print(f"[recover] {msg}", file=sys.stderr)


class BRINGUP_RECOVER:
    @staticmethod
    def run(robot, cfg=None, clock: Clock | None = None, release_brake: bool = True) -> bool:
        """与旧 _recover.py 同容忍度: 各步失败只警告并继续; 返回 enable 是否成功。
        例外: 总线身份核对 (check_bus_identity) 失败直接抛 —— 接错总线 / 主臂在线不是可容忍的瞬态。"""
        clock = clock or MonotonicClock()
        check_bus_identity(robot, clock)
        try:
            robot.clear_joint_error(255)
            _sleep(clock, 0.1)
            robot.reset()
            _sleep(clock, 0.1)
        except Exception as e:
            _warn(f"clear/reset err {e!r}")
        if release_brake:  # 解抱闸: clear_alarm 不解, 需 disable
            try:
                robot.disable()
                _sleep(clock, 0.5)
            except Exception as e:
                _warn(f"disable err {e!r}")
        try:
            _disable_linkage(robot, clock)
        except HardwareError as e:
            _warn(f"linkage off err {e!r}")
        t0 = clock.now()
        while clock.now() - t0 < ENABLE_TIMEOUT_S:
            try:
                if robot.enable():
                    return True
            except Exception as e:
                _warn(f"enable exception {e!r}")
            _sleep(clock, 0.05)
        _warn("enable FAILED")
        return False
