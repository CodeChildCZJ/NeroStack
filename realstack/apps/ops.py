"""运维命令: probe (只读体检) / home (回 SAFE_HOME) / recover (清错解抱闸再回 home)。

对标: vla/_readonly_probe.py (只读探针) + vla/_recover.py (一键恢复) + ros2 `ros2 control` 的运维动词。
差异: probe 走 NeroSdkArm.connect_readonly (不 enable / 不解抱闸 / 不动臂) 并额外抓两路相机各一帧存 <logging.root>/_probe/;
      recover 成败只看 HomeMover.go 的逐轴误差 (R9: 旧 _recover 的 TIMEOUT 是假报警), 逐轴全部打印, 到位才退出码 0;
      home 与 recover 共用 do_home; 夹爪/到位容差沿用 HomeMover 默认 (1 deg, 20 s)。
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from realstack.config.calib import load_safe_home
from realstack.control.home import HomeMover, HomeResult
from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import HardwareError


def print_joint_errors(res: HomeResult) -> None:
    for i, e in enumerate(res.per_joint_err):
        print(f"  j{i + 1} 误差 {math.degrees(float(e)):8.3f} deg")
    print(f"  最大误差 {math.degrees(res.max_err_rad):.3f} deg  到位={res.reached}")


def do_home(profile, arm, gripper, clock: Clock, release: bool = True) -> HomeResult:
    """release=True (默认, 11-11 czj): 先张开夹爪放下东西 -> 回 home -> 再闭爪; False = 旧行为 (关节夹爪同时发)。"""
    q_home, g_home = load_safe_home(profile.safe_home_file)
    hw = profile.hardware
    # 慢一半 -> 到位等待上限也放宽一倍 (默认 20 s)
    hm = HomeMover(arm, gripper, hw.gripper_force_n, clock, timeout_s=40.0)
    slow = hw.home_speed != hw.speed_percent and hasattr(arm, "set_speed_percent")
    if slow:  # 11-11 czj: 回 home 慢一半; 结束 (含异常) 恢复正常速度
        arm.set_speed_percent(hw.home_speed)
        print(f"  回 home 速度 {hw.home_speed}% (正常 {hw.speed_percent}%)")
    try:
        return _do_home_inner(hm, q_home, g_home, gripper, release)
    finally:
        if slow:
            try:
                arm.set_speed_percent(hw.speed_percent)
            except Exception:  # noqa: BLE001 — 恢复失败不掩盖回 home 的结果; 下次连接 bringup 会重设
                pass


def _do_home_inner(hm, q_home, g_home, gripper, release: bool) -> HomeResult:
    if release and gripper is not None:
        print("  [1/3] 张开夹爪 -> [2/3] 回 home -> [3/3] 闭爪")
        res = hm.go_release(q_home, g_home, GRIP_OPEN_MM / 1000.0)
        st, w = hm.open_status
        print(f"  张开: {_GRIP_MSG.get(st, st)}" + (f" ({1000 * w:.1f} mm)" if w is not None else ""))
    else:
        res = hm.go(q_home, g_home)
    print_joint_errors(res)
    print_gripper_status(hm, g_home)
    return res


_GRIP_MSG = {"reached": "到位", "blocked": "被挡住停下 (夹着东西? 先 gripper 1 张开)",
             "no_move": "重发后仍一动没动 (夹爪指令丢失/夹爪故障)", "timeout": "超时未到位",
             "unreadable": "读不到夹爪"}


def print_gripper_status(hm, g_target) -> None:
    st, w = getattr(hm, "grip_status", ("none", None))
    if st == "none":
        return
    ws = f"{1000 * w:.1f} mm" if w is not None else "?"
    rs = getattr(hm, "grip_resends", 0)
    print(f"  夹爪 实测 {ws} (目标 {1000 * float(g_target):.1f} mm) -> {_GRIP_MSG.get(st, st)}"
          + (f"  [重发 {rs} 次]" if rs else ""))


def probe_report(profile, arm, cams: dict, out_dir: Path) -> int:
    """只读体检; arm 须已 connect_readonly。返回退出码 (关节/相机读不到 = 1)。"""
    rc = 0
    q_home, g_home = load_safe_home(profile.safe_home_file)
    robot = getattr(arm, "robot", None)
    s = robot.get_arm_status() if robot is not None and hasattr(robot, "get_arm_status") else None
    if s is not None and getattr(s, "msg", None) is not None:
        m = s.msg
        print(f"ctrl_mode={m.ctrl_mode} arm_status={m.arm_status} motion_status={m.motion_status} "
              f"teach_status={getattr(m, 'teach_status', '?')}")
        es = getattr(m, "err_status", None)
        errs = es.to_dict() if hasattr(es, "to_dict") else {}
        hot = {k: v for k, v in errs.items() if v}
        print(f"err_code={getattr(m, 'err_code', '?')} 置位的错误位={hot if hot else '无'}")
    else:
        print("arm_status: 读不到")
    if robot is not None:  # 总线身份 (只读): 是从臂总线吗 / 主臂在线吗 (2026-11-10 上机加)
        from realstack.hw.nero.sequences import check_bus_identity
        try:
            c = check_bus_identity(robot, MonotonicClock())
            if not c.get("skipped"):
                print(f"总线身份 OK: 从臂反馈 {c['follower']} 帧, 无主臂控制帧 (0.3 s)")
        except HardwareError as e:
            print(f"[警告] 总线身份: {e}")
            rc = 1
    try:
        q = np.asarray(arm.read().q, dtype=np.float64)
        for i in range(7):
            print(f"  j{i + 1} = {math.degrees(q[i]):8.2f} deg  vs safe_home {math.degrees(q_home[i]):8.2f}  "
                  f"误差 {math.degrees(q[i] - q_home[i]):+7.2f} deg")
    except Exception as e:
        print(f"关节角: 读不到 ({e!r})")
        rc = 1
    getter = getattr(robot, "get_end_effector", None)
    eff = getter() if getter is not None else None
    if eff is not None:
        try:
            gs = eff.get_gripper_status()
            print(f"夹爪 = {float(gs.msg.value) * 1000.0:.1f} mm  (safe_home {g_home * 1000.0:.1f} mm)")
        except Exception as e:
            print(f"夹爪读取异常: {e!r}")
    else:
        print("夹爪: 只读探针不读取 (设计如此: SDK 需 init_effector 才有夹爪句柄, 不影响关节结论)")
    out_dir.mkdir(parents=True, exist_ok=True)
    import cv2
    for name, cam in cams.items():
        try:
            f = cam.read()
            path = out_dir / f"{name}.png"
            cv2.imwrite(str(path), cv2.cvtColor(f.value.rgb, cv2.COLOR_RGB2BGR))
            print(f"相机 {name}: {f.value.rgb.shape} -> {path}")
        except Exception as e:
            print(f"相机 {name}: 抓帧失败 ({e!r})")
            rc = 1
    print("探针结束: 未 enable / 未解抱闸 / 未发任何运动指令")
    return rc


def _profile_parser(prog: str, desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=prog, description=desc)
    from realstack.config.loader import DEFAULT_PROFILE
    ap.add_argument("--profile", default=DEFAULT_PROFILE, help=f"profile 名或 yaml 路径 (默认 {DEFAULT_PROFILE})")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V",
                    help="点路径覆盖 profile (可重复), 如 --set hardware.can_interface=socketcan hardware.can_channel=can0")
    return ap


def _load(a):
    from realstack.config.loader import load_profile
    return load_profile(a.profile, [kv for grp in a.overrides for kv in grp])


def probe_main(argv: list[str], arm_factory=None, camera_factory=None) -> int:
    from realstack.config.loader import load_profile
    ap = _profile_parser("realstack probe", "只读体检: 不使能, 不解抱闸, 不动臂")
    ap.add_argument("--no-cameras", action="store_true", help="只检查机械臂与夹爪, 不打开相机")
    a = ap.parse_args(argv)
    profile = _load(a)
    clock = MonotonicClock()
    if arm_factory is None:
        import realstack.hw.nero  # noqa: F401
        from realstack.hw.base import arm_registry
        from realstack.hw.session import arm_extra_kwargs
        arm = arm_registry.create(profile.hardware.arm, clock=clock, cfg=profile.hardware,
                                  **arm_extra_kwargs(profile))
    else:
        arm = arm_factory(profile)
    arm.connect_readonly()
    cams: dict = {}
    try:
        if not a.no_cameras:
            if camera_factory is None:  # 直连 opencv 或常驻相机服务, 按 hardware.camera_source
                from realstack.hw.cameras.factory import make_cameras
                cams = make_cameras(profile.hardware, clock)
            else:
                cams = camera_factory(profile)
            for c in cams.values():
                c.open()
        return probe_report(profile, arm, cams, Path(profile.logging.root) / "_probe")
    finally:
        for c in cams.values():
            try:
                c.close()
            except Exception:
                pass
        arm.release()


def home_main(argv: list[str], session_factory=None) -> int:
    from realstack.config.loader import load_profile
    a = _profile_parser("realstack home", "使能并回 SAFE_HOME, 等到位, 打印逐轴误差").parse_args(argv)
    profile = _load(a)
    clock = MonotonicClock()
    if session_factory is None:
        from realstack.hw.session import HardwareSession
        session = HardwareSession.from_profile(profile, False, clock, cameras=False)
    else:
        session = session_factory(profile)
    with session:  # connect() = BRINGUP_INFER
        res = do_home(profile, session.arm, session.gripper, clock)
    return 0 if res.reached else 1


GRIP_OPEN_MM = 76.0


def parse_gripper_arg(text: str) -> float | None:
    """夹爪参数 -> 开口 mm。0 = 闭 / 1 = 全开 (76 mm, 同 ref 约定 [0,1]) / 0~1 按比例; open / close;
    带 mm 后缀 = 毫米; 无后缀且 > 1 的数也按毫米 (兼容旧写法)。不认识返回 None。"""
    t = text.strip().lower()
    if t in ("open", "close"):
        return GRIP_OPEN_MM if t == "open" else 0.0
    mm = t.endswith("mm")
    try:
        v = float(t[:-2] if mm else t)
    except ValueError:
        return None
    if mm or v > 1.0 or v < 0.0:
        return v
    return v * GRIP_OPEN_MM


GRIP_FAULT_KEYS = ("driver_error_status", "motor_overheating", "driver_overheating", "driver_overcurrent",
                   "voltage_too_low")


def grip_faults(h: dict | None) -> list[str]:
    return [] if h is None else [k for k in GRIP_FAULT_KEYS if h.get(k)]


def ensure_gripper_healthy(gripper, force_reset: bool = False, sleep=None) -> bool:
    """11-23: 夹爪电机过热 -> 驱动报错并自锁 disable, 之后开合命令全被忽略 (看起来就是"夹爪不动")。
    有报错 (或 force_reset) -> 打印原因并 reset_gripper 清掉, 再读一次核对。驱动不支持 health 的 (假夹爪) 直接 True。"""
    import time as _t
    sleep = sleep or _t.sleep
    if not hasattr(gripper, "health"):
        return True
    h = gripper.health()
    bad = grip_faults(h)
    print(f"[gripper] 驱动状态: {h}")
    if not bad and not force_reset:
        return True
    if bad:
        print(f"[gripper] 驱动报错 {bad} -> 清报错 (过热的话先让它凉 10 分钟, 并别让夹爪长时间夹着东西使劲)")
    gripper.reset()
    sleep(1.0)
    h2 = gripper.health()
    left = grip_faults(h2)
    print(f"[gripper] 清完: {h2}" + ("" if not left else f"  仍有 {left}: 等它凉下来再跑一次 realstack gripper reset; 还不行夹爪断电重启"))
    return not left


def gripper_main(argv: list[str], session_factory=None) -> int:
    """只动夹爪 (不动臂): open / close / <mm>。2026-11-11 上机加: run 结束时夹爪夹着东西, home 会把夹爪也闭上
    (SAFE_HOME 夹爪 0.45 mm), 需要先单独张开。连接 = BRINGUP_INFER (同 home), 不发任何关节指令。"""
    ap = _profile_parser("realstack gripper", "只动夹爪: 0 = 闭合 / 1 = 全开 / 0~1 按比例 / 40mm = 指定毫米")
    ap.add_argument("action", help="0 (闭) | 1 (全开 76 mm) | 0.5 (半开) | open | close | 40mm | reset (只清驱动报错, 不动)")
    ap.add_argument("--wait", type=float, default=2.0, help="(已不用: 现在下发后读回核对, 没动会重发, 最多 4 s)")
    a = ap.parse_args(argv)
    profile = _load(a)
    do_reset = a.action.strip().lower() == "reset"
    width_mm = None if do_reset else parse_gripper_arg(a.action)
    if width_mm is None and not do_reset:
        print(f"[gripper] 不认识 {a.action!r}: 用 0 (闭) / 1 (开) / 0~1 比例 / open / close / 毫米数如 40mm")
        return 2
    if not do_reset and not 0.0 <= width_mm <= 100.0:
        print(f"[gripper] 开口 {width_mm} mm 超范围 [0, 100]")
        return 2
    clock = MonotonicClock()
    if session_factory is None:
        from realstack.hw.session import HardwareSession
        session = HardwareSession.from_profile(profile, False, clock, cameras=False)
    else:
        session = session_factory(profile)
    with session:
        if session.gripper is None:
            print("[gripper] 这个 profile 没有夹爪")
            return 1
        if not ensure_gripper_healthy(session.gripper, force_reset=do_reset):
            return 1
        if do_reset:
            return 0
        from realstack.control.home import HomeMover, read_gripper_wait
        before = read_gripper_wait(session.gripper, clock)
        hm = HomeMover(session.arm, session.gripper, profile.hardware.gripper_force_n, clock)
        hm.send_only_gripper(width_mm / 1000.0)
        hm.grip_status = hm.settle_gripper(width_mm / 1000.0, before)
    b = f"{1000 * before:.1f} mm" if before is not None else "?"
    print(f"[gripper] {b} -> 命令 {width_mm:.1f} mm")
    print_gripper_status(hm, width_mm / 1000.0)
    return 0 if hm.grip_status[0] in ("reached", "blocked") else 1


def recover_main(argv: list[str], arm_factory=None) -> int:
    """成败只看 HomeMover.go 的逐轴结果 (R9), 不看 enable 返回值 / 回包 TIMEOUT。"""
    from realstack.config.loader import load_profile
    ap = _profile_parser("realstack recover", "清错 + 解抱闸 + 重新使能, 再回 SAFE_HOME")
    ap.add_argument("--no-brake-release", action="store_true", help="跳过 disable 解抱闸 (绿灯状态用)")
    a = ap.parse_args(argv)
    profile = _load(a)
    clock = MonotonicClock()
    if arm_factory is None:
        import realstack.hw.nero  # noqa: F401
        from realstack.hw.base import arm_registry, gripper_registry
        from realstack.hw.session import arm_extra_kwargs
        arm = arm_registry.create(profile.hardware.arm, clock=clock, cfg=profile.hardware,
                                  **arm_extra_kwargs(profile))
        gripper = gripper_registry.create(profile.hardware.arm, clock=clock, cfg=profile.hardware, arm=arm)
    else:
        arm, gripper = arm_factory(profile)
    arm.connect_readonly()
    try:
        enabled = arm.recover(release_brake=not a.no_brake_release)
        print(f"[recover] enable 返回 {enabled} (仅参考, 成败以逐轴误差为准)")
        arm.prepare_motion()
        res = do_home(profile, arm, gripper, clock)
    finally:
        arm.release()
    return 0 if res.reached else 1
