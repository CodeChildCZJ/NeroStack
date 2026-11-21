"""硬件会话: 统一 connect/open 与释放顺序, 并保证 CAN 通道进程内独占。

对标: ros2_control ResourceManager (资源生命周期统一管理) + LeRobot Robot.connect/disconnect。
差异: __exit__ 先关相机再 release() 臂, 且从不 disconnect (NERO disconnect 会红灯);
     进程内全局表防止同一 (can_interface, can_channel) 被两个会话同时占用。
"""
from __future__ import annotations

import threading
import time

from realstack.core.clock import Clock
from realstack.core.errors import ConfigError, HardwareError
from realstack.hw.base import (ArmDriver, Camera, GripperDriver, arm_registry,
                               camera_registry, gripper_registry)

FIRST_GRIP_TIMEOUT_S = 1.5  # 连上后等首个夹爪状态帧的上限


def arm_extra_kwargs(p) -> dict:
    """真臂驱动的额外构造参数 (默认 {} = Plan 1 行为)。hardware.sdk_joint_limits_from_safety=true 时
    给 {"joint_limits_rad": safety.joint_limits_file 的 (7,2) rad}, 让 SDK 钳位与安全层用同一组数;
    此时要求 SAFE_HOME 落在限位内, 否则 SDK 会把回 home 夹在限位上 (出厂表就不含 SAFE_HOME)。"""
    if not getattr(p.hardware, "sdk_joint_limits_from_safety", False):
        return {}
    import numpy as np

    from realstack.config.calib import load_joint_limits, load_safe_home
    lim = load_joint_limits(p.safety.joint_limits_file)
    home, _ = load_safe_home(p.safe_home_file)
    out = [(j + 1, float(np.rad2deg(home[j])), float(np.rad2deg(lim[j, 0])), float(np.rad2deg(lim[j, 1])))
           for j in range(7) if not (lim[j, 0] <= home[j] <= lim[j, 1])]
    if out:
        raise ConfigError("hardware.sdk_joint_limits_from_safety=true 但 safe_home 超出 safety.joint_limits_file "
                          f"(joint, home_deg, lo_deg, hi_deg)={out}; 先按 realstack/docs/TUNING_ON_ROBOT.md "
                          "实测限位 (calib/joint_limits_measured.yaml.template)")
    return {"joint_limits_rad": lim}


_OWNED: set[tuple[str, str]] = set()
_LOCK = threading.Lock()


class HardwareSession:
    def __init__(self, arm: ArmDriver, gripper: GripperDriver | None,
                 cameras: dict[str, Camera], can_key: tuple[str, str] | None = None):
        self.arm = arm
        self.gripper = gripper
        self.cameras = cameras
        self.can_key = can_key
        self._claimed = False

    def __enter__(self):
        if self.can_key is not None:
            with _LOCK:
                if self.can_key in _OWNED:
                    raise HardwareError(f"CAN channel {self.can_key} already owned")
                _OWNED.add(self.can_key)
            self._claimed = True
        try:
            # 相机并行打开, 且与连臂同时进行 (11-11 实测: 每个相机 open ~3.2 s = DShow 协商 + 30 帧预热, 串行两路 6.4 s
            # 是 run 启动的大头)。各相机对象互不共享状态, 并行安全; 任一失败 -> 抛出, 由下面统一 teardown。
            errs: list[BaseException] = []

            def _open(c):
                try:
                    c.open()
                except BaseException as e:  # noqa: BLE001 — 线程里收集, 主线程再抛
                    errs.append(e)
            threads = [threading.Thread(target=_open, args=(c,), daemon=True, name=f"open[{n}]")
                       for n, c in self.cameras.items()]
            for t in threads:
                t.start()
            try:
                self.arm.connect()
                self._wait_first_gripper()
            finally:
                for t in threads:
                    t.join()
            if errs:
                raise errs[0]
        except BaseException:
            self._teardown()
            raise
        return self

    def _wait_first_gripper(self) -> None:
        """连上后等第一个夹爪状态帧 (<= FIRST_GRIP_TIMEOUT_S)。11-11 上机: 相机改走常驻服务 (open 毫秒级) 后
        run 启动太快, 第一拍读夹爪 = get_gripper_status 返回 None -> HardwareReadError (以前开相机 3-6 s 把它盖住了;
        home/gripper 命令早先已单独修过, 这里统一兜住所有走 HardwareSession 的程序)。超时不抛: 交给原有的首读报错。"""
        g = self.gripper
        if g is None:
            return
        deadline = time.perf_counter() + FIRST_GRIP_TIMEOUT_S
        while True:
            try:
                g.read()
                return
            except Exception:  # noqa: BLE001
                if time.perf_counter() >= deadline:
                    return
                time.sleep(0.02)

    def _teardown(self):
        errs = []
        try:
            for c in self.cameras.values():
                try:
                    c.close()
                except Exception as e:  # 收集, 仍要释放臂
                    errs.append(e)
            self.arm.release()
        finally:
            if self._claimed:
                with _LOCK:
                    _OWNED.discard(self.can_key)
                self._claimed = False
        if errs:
            raise errs[0]

    def __exit__(self, *exc):
        self._teardown()
        return False

    @classmethod
    def from_profile(cls, p, dry_run: bool, clock: Clock, cameras: bool = True) -> "HardwareSession":
        """cameras=False: 不开相机 (home / gripper 只要臂和夹爪; 开两路相机要 ~6 s, 11-11 实测)。"""
        import realstack.hw.fake.arm  # noqa: F401  注册 fake/null
        import realstack.hw.fake.camera  # noqa: F401
        for mod in ("realstack.hw.nero", "realstack.hw.cameras"):
            try:
                __import__(mod)
            except ModuleNotFoundError as e:
                if e.name is None or not (mod == e.name or mod.startswith(e.name + ".")):
                    raise  # 可选模块自身缺失才忽略, 其内部缺依赖要暴露
        hw = p.hardware
        arm_name = hw.arm
        if dry_run:  # 旧 dry-run: 只替换臂/夹爪, 相机仍按 profile 开真的
            arm = arm_registry.create("null", clock=clock, cfg=hw)
            gripper = gripper_registry.create("null", clock=clock, cfg=hw)
        else:
            arm = arm_registry.create(arm_name, clock=clock, cfg=hw, **arm_extra_kwargs(p))
            try:
                gripper = gripper_registry.create(arm_name, clock=clock, cfg=hw, arm=arm)
            except ConfigError:
                gripper = None
        cams = {}
        if cameras and arm_name == "fake":  # 假臂 = 假相机 (不探测服务)
            cams = {cc.name: camera_registry.create("fake", name=cc.name, clock=clock, cfg=cc, hw=hw)
                    for cc in hw.cameras}
        elif cameras:  # 直连 opencv 或常驻相机服务, 按 hardware.camera_source (hw/cameras/factory.py)
            from realstack.hw.cameras.factory import make_cameras
            cams = make_cameras(hw, clock)
        key = None if dry_run else (hw.can_interface, hw.can_channel)
        return cls(arm, gripper, cams, can_key=key)
