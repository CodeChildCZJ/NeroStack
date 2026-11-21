"""真机运行装配: 按 profile 从各注册表组装 ControlLoop, 并完成启动序列 (回 home -> 安全基线 -> server 探针)。

对标: experiments/agilex_route/client_b.py main() 的装配段 (policy/broker/SafetyFilter/env.reset) + LeRobot
      record.py 的 make_robot/make_policy 工厂; 启动序列对标 vla/nero_env.reset (move_cpv 回 home 不等, 再读状态重置基线)。
      CLI 入口 main() 对标 lerobot-record (参数解析 + 装配 + 录制) 与 ros2 run <pkg> <node>。
差异: 组装集中在一个函数 assemble_loop (真机 / 回放 / 测试共用); 启动期探针 probe.check_server 先推理一次
      (旧代码第一次推理在 tick 0, JIT 卡 ~21s), 形状不对直接抛异常退出; 事件 sink = RunRecord (无记录时为 ListSink)。
      main() 先建 policy 客户端再进 HardwareSession (ruling R18, = client_b 先连 server 再使能臂: server 不通不会
      留下一条已使能的臂); 探针之后再取一次新快照重设安全基线 (ruling R19, 旧代码基线取在 move_cpv 刚发出时,
      首拍限速会把臂往回 home 前的位姿拉)。停止只认 Ctrl+C (viz 窗口 q/关闭不停), 退出时关 viz 窗口。
      Plan 3 T6: hardware.leader.enabled -> 进会话后建 CAN 嗅探器 + NeroLeaderArm (build_leader; sdk_bus 挂 SDK 帧回调,
      每个会话重建 —— 嗅探器缓存了 SDK _ctx, 臂重连后旧实例不可复用), hub 带主臂 -> telemetry 多 extra_leader_* 列;
      teleop.enabled -> 仲裁器多一个 TeleopSource (t 接管 / b 交还, 需 leader); client=None (只遥操, 采集
      software_teleop 用) -> 无策略来源、活动来源 = TELEOP、不跑探针。停止顺序: 先 sniffer.stop() 再离开会话
      (arm.release)。RunRecord meta.collect_mode = "policy"。
      policy.action_hz < control.hz (默认 None 不装): PolicySource 外包 StepRateAdapter (policy/rate.py), 其与执行器的
      事件经 StepTickSink 改记到控制拍; RunRecord 录像 fps = action_hz (video_fps)。
"""
from __future__ import annotations

import math

import argparse
from dataclasses import dataclass
from typing import Callable

import realstack.perception.contracts.agilex_b8  # noqa: F401  注册契约
import realstack.perception.contracts.openpi_a32  # noqa: F401
import realstack.policy.executors.sync  # noqa: F401  注册执行器
import realstack.policy.executors.prefetch  # noqa: F401
import realstack.policy.executors.blend  # noqa: F401
import realstack.policy.executors.rtc  # noqa: F401
import realstack.control.movej  # noqa: F401  注册运动后端
import realstack.control.streaming  # noqa: F401  注册 streaming_js (Plan 2a, 默认不用)
import realstack.control.mit  # noqa: F401  注册 mit (Plan 2a, 默认不用)
from realstack.config.calib import load_safe_home
from realstack.config.schema import decoupled_action_hz
from realstack.control.base import motion_registry
from realstack.control.home import HomeMover
from realstack.core.clock import Clock
from realstack.core.errors import ConfigError, ContractError
from realstack.core.events import ListSink, LoopEvent, NullInterventionSource
from realstack.core.types import JointTarget, Source
from realstack.perception.contracts.base import contract_registry
from realstack.perception.hub import SensorHub
from realstack.policy.arbiter import Arbiter
from realstack.policy.executors.base import executor_registry
from realstack.policy.loop import ControlLoop, LoopParts
from realstack.policy.probe import check_server
from realstack.policy.rate import StepRateAdapter, StepTickSink
from realstack.policy.shapers import shaper_registry
from realstack.policy.shapers_builtin import create_shaper  # 同时注册内置 shaper
from realstack.policy.sources import HoldSource, PolicySource
from realstack.policy.teleop import arbiter_teleop_kwargs, teleop_source_from_profile
from realstack.safety.chain import SafetyChain
from realstack.safety.faults import FaultCounter
from realstack.safety.state import SafetyState
from realstack.safety.torque import build_torque_faults, build_torque_monitor
from realstack.safety.watchdog import Watchdog


def camera_latency_for(profile, warn: Callable[[str], None] = print) -> dict[str, float]:
    """加载 profile.hardware.camera_latency_file; 条目 index/分辨率与当前 profile 不符 -> 警告并不使用。-> {相机名: 秒}"""
    from realstack.config.calib import load_camera_latency
    from realstack.hw.cameras.mapping import resolve_camera_indices
    hw = profile.hardware
    if hw.camera_latency_file is None:
        return {}
    try:
        cal = load_camera_latency(hw.camera_latency_file)
    except ConfigError as e:  # 缺失/损坏: 警告并不使用, 不阻断上机
        warn(f"[warn] 相机延迟标定文件不可用, 不使用: {e}")
        return {}
    indices = resolve_camera_indices(hw)
    out: dict[str, float] = {}
    for cc in hw.cameras:
        e = cal.get(cc.name)
        if e is None:
            continue
        if int(e["index"]) != indices[cc.name] or (int(e["width"]), int(e["height"])) != (cc.width, cc.height):
            warn(f"[warn] 相机 '{cc.name}' 延迟标定不匹配 (标定 index={e['index']} {e['width']}x{e['height']}, "
                 f"当前 index={indices[cc.name]} {cc.width}x{cc.height}), 不使用; 请重跑 latency-probe")
            continue
        out[cc.name] = float(e["median_ms"]) / 1000.0
    return out


def build_executor(profile, sink=None):
    """按 policy.executor 建执行器; 各执行器只取自己的 executor_params 项。sink: rtc 上报 rtc_prefix_mismatch。"""
    name, h, ep = profile.policy.executor, profile.control.horizon, profile.policy.executor_params
    if name == "prefetch":
        return executor_registry.create(name, horizon=h, lead=ep.prefetch_lead)
    if name == "blend":
        return executor_registry.create(name, horizon=h, lead=ep.blend_lead, blend_steps=ep.blend_steps,
                                        blend_gripper=ep.blend_gripper)
    if name == "rtc":
        return executor_registry.create(name, horizon=h, lead=ep.rtc_lead, delay_steps=ep.rtc_delay_steps,
                                        prefix_atol=ep.rtc_prefix_atol, sink=sink)
    return executor_registry.create(name, horizon=h)


def _cap_rtc_delay(executor, probe_info) -> None:
    """训练期 RTC 模型 (server metadata rtc_training_max_delay > 0, 11-20 g100_h30_rtc): server 只硬填前 max 步前缀
    (更长的训练没见过), 客户端的承诺前缀也截到同值 —— 否则超出部分 server 自由生成, 每次都报 rtc_prefix_mismatch。"""
    meta = (probe_info or {}).get("metadata") or {}
    m = int(meta.get("rtc_training_max_delay") or 0)
    if m > 0 and hasattr(executor, "max_delay_steps") and m < executor.max_delay_steps:
        print(f"[run] rtc: 模型训练期前缀上限 {m} 步 < H//2 = {executor.max_delay_steps}, 承诺前缀截到 {m}")
        executor.max_delay_steps = m
        executor.min_delay_steps = min(executor.min_delay_steps, m)


def build_contract(profile):
    """按 policy.contract 建契约; policy.allowed_conditioning / image_resize 非默认才传给契约 (默认 = 原样构造)。"""
    kw = {}
    allowed = profile.policy.allowed_conditioning
    if allowed:
        kw["supported_conditioning"] = allowed
    if profile.policy.image_resize is not None:
        kw["image_resize"] = int(profile.policy.image_resize)
    if not kw:
        return contract_registry.create(profile.policy.contract)
    try:
        return contract_registry.create(profile.policy.contract, **kw)
    except TypeError as e:
        raise ContractError(f"contract '{profile.policy.contract}' 不支持 {sorted(kw)}") from e


def build_dispatcher(profile, client, clock: Clock):
    """sync 执行器 -> SyncDispatcher (= Plan 1 同拍推理); 其余 -> 单 worker ThreadDispatcher。"""
    from realstack.policy.dispatch import SyncDispatcher, ThreadDispatcher
    if profile.policy.executor == "sync":
        return SyncDispatcher(client, clock)
    return ThreadDispatcher(client, clock, timeout_s=profile.policy.executor_params.infer_timeout_s)


def build_leader(profile, arm, clock: Clock):
    """hardware.leader.enabled -> (NeroLeaderArm, CanSniffer) 已 start; 否则 (None, None)。须在 arm.connect() 之后调用
    (sdk_bus 挂 SDK 帧回调); 调用方负责先 sniffer.stop() 再 release 臂。"""
    lc = profile.hardware.leader
    if not lc.enabled:
        return None, None
    if profile.teleop.leader_mirror.enabled:
        return build_mirrored_leader(profile, clock)
    from realstack.hw.nero.can_sniffer import make_sniffer
    from realstack.hw.base import leader_registry
    sniffer = make_sniffer(profile.hardware, clock, arm=arm)
    sniffer.start()
    return leader_registry.create("nero_can", sniffer=sniffer, stale_s=lc.stale_s), sniffer


def _leader_mirror_limits(lim, leader_max_deg: dict, leader_min_deg: dict | None = None,
                          margin_deg: float = 0.0) -> "np.ndarray | None":
    """从臂关节限位 (rad, (7,2)) 再叠主臂受控时的固件限位 (LeaderMirrorCfg.leader_max/min_deg, deg), 并向内收 margin_deg。"""
    import numpy as np  # noqa: PLC0415
    if lim is None and not leader_max_deg and not leader_min_deg:
        return None
    out = np.tile([-np.inf, np.inf], (7, 1)) if lim is None else np.array(lim, dtype=np.float64)
    m = np.radians(float(margin_deg))
    for k, v in (leader_max_deg or {}).items():
        j = int(str(k).lstrip("jJ")) - 1
        out[j, 1] = min(out[j, 1], np.radians(float(v)) - m)
    for k, v in (leader_min_deg or {}).items():
        j = int(str(k).lstrip("jJ")) - 1
        out[j, 0] = max(out[j, 0], np.radians(float(v)) + m)
    return out


def build_mirrored_leader(profile, clock: Clock, robot_factory=None):
    """主臂镜像 (11-19): 主臂单独总线由主臂 SDK 打开 (要给主臂发指令), 嗅探器挂在它的帧回调上 (不另开总线, 不抢帧)。
    返回 (NeroLeaderArm, CanSniffer); NeroLeaderArm.mirror = MirrorCoordinator (build_loop 取出放进 LoopParts)。
    须在从臂 connect 之后调用: 从臂通道识别时主臂必须还在主臂模式 (can_detect leader_bus)。"""
    from realstack.hw.base import leader_registry
    from realstack.hw.nero.can_sniffer import CanSniffer
    from realstack.hw.nero.leader_mirror import LeaderMirror
    from realstack.hw.session import arm_extra_kwargs
    from realstack.policy.leader_mirror import MirrorCoordinator
    lc, mc = profile.hardware.leader, profile.teleop.leader_mirror
    if lc.source != "standalone":
        raise ConfigError("teleop.leader_mirror 需要 hardware.leader.source=standalone (主臂单独 USB-CAN)")
    if robot_factory is None:
        from realstack.apps.leader_probe import _leader_sdk
        from realstack.hw.nero.can_detect import resolve_leader_channel
        from realstack.hw.nero.can_sniffer import leader_bus_params
        iface, pref = leader_bus_params(profile.hardware)
        robot = _leader_sdk(profile.hardware, resolve_leader_channel(iface, pref))
    else:
        robot = robot_factory(profile)
    sniffer = CanSniffer(None, clock, ctx_provider=lambda: robot._ctx)
    sniffer.start()
    leader = leader_registry.create("nero_can", sniffer=sniffer, stale_s=lc.stale_s)
    mirror = LeaderMirror(robot, clock, speed_percent=mc.speed_percent, track_hz=mc.track_hz,
                          converge_tol_deg=mc.converge_tol_deg, converge_timeout_s=mc.converge_timeout_s,
                          switch_timeout_s=mc.switch_timeout_s, enable_timeout_s=mc.enable_timeout_s,
                          grip_force_n=mc.grip_force_n, converge_tol_grip_mm=mc.converge_tol_grip_mm,
                          joint_limits_rad=_leader_mirror_limits(arm_extra_kwargs(profile).get("joint_limits_rad"),
                                                                 mc.leader_max_deg, mc.leader_min_deg,
                                                                 mc.leader_limit_margin_deg))
    mirror.start()   # 主臂 SDK 调用全在后台线程: CAN 掉线卡住只判镜像 FAULT, 不卡控制环 (11-19 上机)
    leader.mirror = MirrorCoordinator(mirror)
    print(f"[run] 主臂镜像已开: 策略执行时主臂跟随从臂 (move_j {mc.speed_percent}% @ {mc.track_hz:g} Hz); t 接管时从臂先停, "
          "主臂收敛后切零力拖动再交给你; b 交还后主臂恢复跟随")
    return leader, sniffer


def assemble_loop(profile, *, arm, gripper, cameras: dict, client, clock: Clock, record=None, viz=None,
                  intervention=None, stale_after_s: float = 0.5, probe: bool = True,
                  home: bool = True, leader=None) -> ControlLoop:
    """leader (Plan 3 T6): LeaderArm 或 None; teleop.enabled 时必须给。client=None: 只遥操 (无策略来源, 不探针)。"""
    if gripper is None:
        raise ConfigError("SensorHub 需要夹爪驱动 (session.gripper 为 None)")
    if profile.teleop.enabled and leader is None:
        raise ConfigError("teleop.enabled=true 需要主臂 (hardware.leader.enabled=true 并在会话内建 LeaderArm)")
    if client is None and not profile.teleop.enabled:
        raise ConfigError("client=None (无策略) 只用于遥操: 需要 teleop.enabled=true")
    sink = record if record is not None else ListSink()
    n = profile.safety.fault_hold_after
    state = SafetyState(sink, clock)
    arm_faults = FaultCounter("arm", n, state)
    cam_n = n if profile.safety.camera_fault_hold else 10**9   # false: 只记事件不 HOLD (回放 / 冒烟, 见 SafetyCfg)
    if not profile.safety.camera_fault_hold:
        print("[run] !!! safety.camera_fault_hold=false: 相机断帧不 HOLD (只给回放 / 冒烟测试; 跑 VLA 不要这样)")
    cam_faults = {name: FaultCounter(f"cam_{name}", cam_n, state) for name in cameras}
    write_faults = FaultCounter("write", n, state, stop_after=profile.safety.write_fault_stop_after)
    torque = build_torque_monitor(profile.safety.torque, state, sink)  # 默认关 -> None, hub 不读力矩
    torque_faults = build_torque_faults(profile.safety.torque, n, state)  # 独立计数; log 模式只记不升级
    hub = SensorHub(arm, gripper, cameras, clock, arm_faults=arm_faults, cam_faults=cam_faults,
                    stale_after_s=stale_after_s, camera_latency_s=camera_latency_for(profile) or None,
                    torque_every_n=profile.safety.torque.every_n if torque is not None else 0,
                    torque_faults=torque_faults, leader=leader,
                    rx_gating=bool(getattr(profile.hardware, "rx_freshness", False)))
    contract = build_contract(profile)
    sources = {Source.HOLD: HoldSource()}
    if client is not None:
        ahz = decoupled_action_hz(profile)  # None = 一拍一步 (旧行为, 不装适配器)
        psink = sink if ahz is None else StepTickSink(sink)
        executor = build_executor(profile, sink=psink)
        policy = PolicySource(client, contract, executor, profile.policy.prompt, clock, psink,
                              dispatcher=build_dispatcher(profile, client, clock),
                              first_timeout_s=profile.policy.executor_params.first_infer_timeout_s)
        if ahz is not None:  # 控制拍 -> 策略步 (policy/rate.py): 执行器全程按策略步计
            policy = StepRateAdapter(policy, profile.control.hz, ahz, clock, tick_sink=psink)
        sources[Source.POLICY] = policy
    if profile.teleop.enabled:  # Plan 3 T6: 接线 T5 的 TeleopSource (夹爪刻度 + 限位来自 profile)
        sources[Source.TELEOP] = teleop_source_from_profile(leader, profile, sink, clock)
    active = Source.POLICY if client is not None else Source.TELEOP
    arbiter = Arbiter(sources, active, state, hold_after=n,
                      **arbiter_teleop_kwargs(profile))  # Plan 3 T5: dt = 1/hz + TeleopCfg (无 TELEOP 来源时不生效)
    shapers = [create_shaper(name, profile, sink) for name in profile.policy.shapers]
    safety = SafetyChain.default(profile)
    watchdog = Watchdog(profile.safety.watchdog_timeout_s, clock, state)
    motion = motion_registry.create(profile.control.backend, arm=arm, gripper=gripper,
                                    gripper_force_n=profile.hardware.gripper_force_n, write_faults=write_faults,
                                    **motion_backend_kwargs(profile, clock, sink))
    parts = LoopParts(hub=hub, arbiter=arbiter, shapers=shapers, safety=safety, safety_state=state,
                      watchdog=watchdog, motion=motion, intervention=intervention or NullInterventionSource(),
                      faults=[arm_faults, *cam_faults.values(), write_faults, arbiter.faults,
                              *([torque_faults, torque] if torque is not None else [])],  # resume 时 reset
                      sink=sink, torque=torque, mirror=getattr(leader, "mirror", None))
    if parts.mirror is not None:  # 主臂镜像状态迁移 (leader_mirror 事件) 进 events.jsonl
        parts.mirror.mirror.sink = sink
        tsrc = (getattr(arbiter, "sources", None) or {}).get(Source.TELEOP)
        if tsrc is not None and hasattr(tsrc, "align_ref_limits_rad"):  # 对齐按主臂受控可达范围比 (见 TeleopSource)
            tsrc.align_ref_limits_rad = parts.mirror.mirror.lim

    # 启动序列 = 旧 env.reset(): move_cpv 回 home (不等) -> 读一次状态 -> 安全基线
    if home:
        q_home, g_home = load_safe_home(profile.safe_home_file)
        hw = profile.hardware
        if hw.startup_home == "wait":  # 慢速回起步位并等到位, 不让控制环半路接管 (见 HardwareCfg.startup_home)
            setp = getattr(arm, "set_speed_percent", None)
            if setp is not None:
                setp(hw.home_speed)
            try:
                res = HomeMover(arm, gripper, hw.gripper_force_n, clock, timeout_s=40.0).go(q_home, g_home)
                print(f"[run] 回起步位 ({hw.home_speed}% 速度) 到位={res.reached} 最大误差 "
                      f"{math.degrees(res.max_err_rad):.2f} deg")
            finally:
                if setp is not None:
                    setp(hw.speed_percent)
        else:
            HomeMover(arm, gripper, hw.gripper_force_n, clock).send_only(q_home, g_home)
    snap = hub.snapshot(-1)
    safety.reset(JointTarget(q=snap.arm.value.q, gripper=snap.arm.value.gripper))
    if probe and client is not None:
        info = check_server(client, contract, contract.encode(snap, profile.policy.prompt, {}),
                            profile.control.horizon, profile.policy.expect_action_dim)
        sink.emit(LoopEvent(tick=-1, t=clock.now(), kind="probe", data=info))
        _cap_rtc_delay(executor, info)
    # R19: 回 home (不等) + 探针 (可能 ~21 s JIT) 之后臂已走了一段, 紧接 loop.run 之前用新快照重设基线
    snap = hub.snapshot(-1)
    baseline = JointTarget(q=snap.arm.value.q, gripper=snap.arm.value.gripper)
    safety.reset(baseline)
    sink.emit(LoopEvent(tick=-1, t=clock.now(), kind="safety_baseline",
                        data={"q": [float(x) for x in baseline.q], "gripper": baseline.gripper}))
    loop = ControlLoop(profile, parts, clock, record=record, viz=viz)
    write_faults.on_stop = loop.request_stop   # 总线丢失: FAULT 后本拍结束即停 (safety.write_fault_stop_after)
    return loop


def motion_backend_kwargs(profile, clock: Clock, sink=None) -> dict:
    """非 movej 后端的额外构造参数 (movej 无额外参数, 行为不变); 非 movej 打启动警告 (spec §6 L2)。"""
    c = profile.control
    if c.backend == "movej":
        return {}
    _warn(f"[realstack] ⚠ 运控后端 = {c.backend}, 未经真机 A/B, 仅供实验",
          f"[realstack] WARNING 运控后端 = {c.backend}, 未经真机 A/B, 仅供实验")
    # max_speed_rad_s = 安全链同一限速: 后端每次发送再钳一次 (背靠背推入时插值会超限, fix round 1)
    common = dict(clock=clock, dt_control=1.0 / c.hz, max_speed_rad_s=profile.safety.max_joint_speed_rad_s,
                  sink=sink)
    if c.backend == "streaming_js":
        kw = dict(common, rate_hz=c.streaming.rate_hz, stale_s=c.streaming.stale_s)
        if c.streaming.sag_comp_file is not None:  # 重力下垂补偿: 重力模型由 apps 注入 (control 不 import dynamics)
            from realstack.control.sag import load_sag_comp
            from realstack.dynamics.gravity import load_default_model
            kw["send_transform"] = load_sag_comp(c.streaming.sag_comp_file, load_default_model().torque, clock)
            print(f"[realstack] streaming 重力下垂补偿: {c.streaming.sag_comp_file}")
        sm = c.streaming.smoothing
        if sm.enabled:  # Ruckig 平滑 (D43): v 上限在后端 start() 时按固件 max_spd x speed_percent 读入
            from realstack.config.calib import load_joint_limits
            kw["smoothing"] = {"speed_percent": profile.hardware.speed_percent, "accel": sm.accel_rad_s2,
                               "jerk": sm.jerk_rad_s3}
            kw["joint_limits"] = load_joint_limits(profile.safety.joint_limits_file)
        return kw
    if c.backend == "mit":
        return dict(common, rate_hz=c.mit.rate_hz, kp=c.mit.kp, kd=c.mit.kd, t_ff=c.mit.t_ff,
                    stale_s=c.mit.stale_s)
    return {}  # 其他注册后端: 只给通用参数


def _warn(msg: str, ascii_msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:  # GBK 等控制台编不了 ⚠
        print(ascii_msg, flush=True)


def video_fps(profile) -> float:
    """RunRecord 录像帧率: 解耦时 = policy.action_hz (ControlLoop 只在该网格写帧), 否则 control.hz (旧行为)。"""
    ahz = decoupled_action_hz(profile)
    return float(profile.control.hz) if ahz is None else ahz


def make_client(profile):
    """按 profile 建 openpi websocket 客户端 (构造即连 server, 连不上会一直等/抛错)。"""
    from realstack.policy.transport import transport_registry
    return transport_registry.create("openpi_ws", host=profile.policy.host, port=profile.policy.port)


def build_loop(profile, session, clock: Clock, dry_run: bool, *, client=None, record=None, viz=None,
               intervention=None, leader=None) -> ControlLoop:
    """session = 已 __enter__ 的 HardwareSession。client 缺省按 profile 建 openpi websocket 客户端。

    dry_run 只在会话层生效 (HardwareSession.from_profile 换 null 臂/夹爪, 相机与 server 仍为真); 此处不再使用,
    保留参数以对齐 brief 签名。
    """
    if client is None:  # main() 总是先建好 client 再进会话 (R18); 这里只为直接调用 build_loop 的场合兜底
        client = make_client(profile)
    return assemble_loop(profile, arm=session.arm, gripper=session.gripper, cameras=session.cameras,
                         client=client, clock=clock, record=record, viz=viz, intervention=intervention, leader=leader)


@dataclass
class Factories:
    """可注入工厂 (测试用); main(factories=None) = 真硬件 + 真 server。"""
    session: Callable  # (Profile, dry_run: bool) -> HardwareSession
    client: Callable   # (Profile) -> PolicyClient
    leader: Callable | None = None  # Plan 3 T6: (Profile, session, Clock) -> (LeaderArm | None, sniffer | None)


LAST_RUN_DIR = None  # 最近一次 main() 的 RunRecord 目录 (eval_cli 读取)


def main(argv: list[str], factories: "Factories | None" = None) -> str:
    from realstack.config.loader import load_profile, profile_snapshot
    from realstack.core.clock import MonotonicClock
    from realstack.eval.record import RunRecord
    from realstack.hw.session import HardwareSession

    ap = argparse.ArgumentParser(prog="realstack run", description="推理上机: 组装控制循环并运行")
    ap.add_argument("--profile", default="main", help="profile 名或 yaml 路径 (默认 main = 原 b3_dagger)")
    ap.add_argument("--tag", default="run", help="本次运行标签 (进 RunRecord 目录名)")
    ap.add_argument("--dry-run", action="store_true", help="不连臂 (NullArm), 仍连真相机与真 server")
    ap.add_argument("--max-steps", type=int, default=None, help="最多跑多少拍 (缺省不限, 按 Ctrl+C 停)")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V",
                    help="点路径覆盖 profile, 如 --set control.horizon=8 policy.port=9501")
    ap.add_argument("--live-viz", action="store_true", help="开实时可视化窗口")
    ap.add_argument("--intervention", action="store_true", help="开键盘干预源 (控制台按键, 与 viz 窗口无关)")
    a = ap.parse_args(argv)
    profile = load_profile(a.profile, [kv for grp in a.overrides for kv in grp])
    clock = MonotonicClock()
    p = profile
    print(f"[run] profile={p.name} dry_run={a.dry_run}")
    print(f"[run] server={p.policy.host}:{p.policy.port} contract={p.policy.contract} "
          f"horizon={p.control.horizon} executor={p.policy.executor} backend={p.control.backend} "
          f"shapers={list(p.policy.shapers)}")
    if decoupled_action_hz(p) is not None:
        print(f"[run] 控制环 {p.control.hz:g} Hz / 策略动作 {p.policy.action_hz:g} 步每秒 (步间关节线性插值, "
              f"+≤1 步延迟; 录像 {video_fps(p):g} fps)")
    if p.safety.torque.enabled:
        print(f"[run] 力矩监测已开: mode={p.safety.torque.mode} every_n={p.safety.torque.every_n} "
              f"thresholds_nm={p.safety.torque.thresholds_nm}")
    session = (factories.session(profile, a.dry_run) if factories
               else HardwareSession.from_profile(profile, a.dry_run, clock))  # 只构造驱动, __enter__ 才连臂
    viz = None
    if a.live_viz or profile.logging.live_viz:
        from realstack.eval.viz import LiveViz
        viz = LiveViz()
    kb = None
    if a.intervention or profile.intervention.enabled:
        from realstack.flywheel.keyboard import KeyboardInterventionSource
        kb = KeyboardInterventionSource(profile.intervention.keymap, clock=clock)
        print("[run] 键盘干预已开: " + " ".join(f"{k}={v[0]}" for k, v in profile.intervention.keymap.items()))
    record = RunRecord(profile.logging.root, a.tag, profile_snapshot(profile), video=profile.logging.video,
                       fps=video_fps(profile), clock=clock, extra_meta={"collect_mode": "policy",
                                   "leader_gripper_scale": float(profile.teleop.leader_gripper_scale)})
    global LAST_RUN_DIR
    LAST_RUN_DIR = record.dir
    print(f"[run] RunRecord 目录: {record.dir}")
    print("[run] 停止: 在本终端按 Ctrl+C (viz 窗口按 q / 关窗口不会停止运行)")
    try:
        # R18: 先连 server 再进会话 (使能臂); server 不通时臂从未使能
        client = factories.client(profile) if factories else make_client(profile)
        with session:
            mk_leader = factories.leader if factories and factories.leader else build_leader
            leader, sniffer = mk_leader(profile, session.arm, clock)  # Plan 3 T6; 未启用 -> (None, None)
            try:
                if leader is not None:
                    print(f"[run] 主臂读数已开 (source={profile.hardware.leader.source}); "
                          f"teleop={'on (t 接管 / b 交还)' if profile.teleop.enabled else 'off'}")
                loop = build_loop(profile, session, clock, a.dry_run, client=client, record=record, viz=viz,
                                  intervention=kb, leader=leader)
                try:
                    status = loop.run(max_steps=a.max_steps)
                finally:  # 后台推理线程 (非 sync 执行器) 有界 join
                    close = getattr(loop.parts.arbiter.sources.get(Source.POLICY), "close", None)
                    if close is not None:
                        close()
            finally:  # 先停嗅探器再离开会话 (arm.release)
                mirror = getattr(leader, "mirror", None)
                if mirror is not None:  # 11-19 主臂镜像: 退出前尽力把主臂切回主臂模式 (零力拖动)
                    mirror.close()
                if sniffer is not None:
                    sniffer.stop()
    except KeyboardInterrupt:  # 启动期 (连 server / 回 home / 探针) 按 Ctrl+C: 记 interrupted, 不打 traceback
        record.close("interrupted")
        print("[run] 被中断")
        return "interrupted"
    except BaseException as e:  # 启动期失败; loop.run 自己会 close record, close 幂等
        record.close("error", repr(e))
        raise
    finally:
        if kb is not None:
            kb.close()
        if viz is not None and hasattr(viz, "close"):
            try:
                viz.close()
            except Exception:
                pass
    print(f"[run] 结束: {status}")
    return status
