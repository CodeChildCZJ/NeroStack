"""realstack leader-probe: 主臂 "零力拖动 (主臂模式) <-> 受控 (位置控制)" 切换上机探针 (2026-11-19)。

目的: 主臂镜像 (DAgger 方案 A ①) 的可行性 —— 策略执行时让主臂受控跟随从臂, 人要接管时切回零力拖动, 免去 7 关节手动对位。
     需要实测: 切换要多久 / 切换瞬间关节跳不跳、掉不掉 / 固件 (V112+) 认不认这些命令 / 主臂夹爪扳机能不能控制。
流程 (每步等 Enter; q = 中止; 中止 / 异常 / Ctrl+C -> 尽力把主臂切回主臂模式):
  0. 只读: 从臂只读连接 (connect_readonly, 不使能不动), 主臂单独总线 SDK 连接 (只收帧); 读固件 / 状态 / 主从关节差。
  1. 切成受控臂: set_follower_mode() (先发模式帧 push=0x02, 再发 linkage 0xFC "运动输出臂")。11-19 上机实测: linkage 0x00
     在协议里是 "无效", 发了 6 s 总线不变 —— 不能用 0x00 / set_normal_mode (V112 空操作);
     等总线上主臂控制帧 0x155.. 消失、关节反馈 0x251.. 出现 -> 记耗时 + 切换前后关节读数差 (跳变)。
  2. 使能 + 原地保持: enable -> set_speed_percent(--speed) -> J 模式 -> move_j(当前读数), 采 --hold-s 秒看漂移。
  3. 对齐到从臂: move_j(从臂实测 q), 固件规划, --speed% 速度; 等到 max|误差| < --tol-deg 或超时。
  (可选 --try-gripper) 3b. 主臂夹爪扳机能否控制: init_effector + move_gripper_m(从臂夹爪开度), 看读数变不变。
  4. 切回零力拖动: set_leader_mode() -> 等主臂控制帧恢复, 记耗时; 采 --after-s 秒主臂读数看有没有掉 / 跳 (此时可手推试手感)。
产出: <logging.root>/leader_probe/<stamp>/{report.json, log.npz}。
安全: 主臂只走固件规划的 move_j (低速, 目标 = 从臂实测 q 且在关节限位表内, 否则拒绝); 从臂全程只读。
     czj 11-19: 主臂不另做安全层 (人在旁边) —— 这里只沿用限位表检查目标, 不加额外守护。
对标: AgileX piper_sdk MasterSlaveConfig(0xFA/0xFC/0x00) 主从角色切换 (官方 double_piper.MD); 社区经验 "切换前后各等
     ~1 s"; RoboCopilot / I3L 的 "执行时主臂跟随, 接管时切柔顺" 是本探针要验证的目标形态。
差异: 不走 ControlLoop (一次性上机工具); 帧计数经 SDK DriverContext 回调 (同 sequences.check_bus_identity, 不另开 recv)。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import HardwareError
from realstack.hw.nero.sequences import FOLLOWER_FB_IDS, LEADER_CTRL_IDS

OBS_WINDOW_S = 0.1


class _Abort(Exception):
    pass


@dataclass
class ProbeCfg:
    speed_percent: int = 10
    hold_s: float = 2.0
    tol_deg: float = 0.5
    align_timeout_s: float = 40.0
    switch_timeout_s: float = 6.0
    after_s: float = 3.0
    enable_timeout_s: float = 5.0
    try_gripper: bool = False
    gripper_force_n: float = 1.0


@dataclass
class Report:
    steps: dict = field(default_factory=dict)
    status: str = "running"
    msg: str = ""
    leader_mode_restored: bool | None = None


def observe(robot, clock: Clock, window_s: float = OBS_WINDOW_S) -> dict:
    """窗口内主臂总线上的帧计数 {"fb": 关节反馈 0x251.., "ctrl": 主臂控制帧 0x155.., "other": n}。经 SDK 帧回调, 用后摘除。"""
    ctx = (getattr(robot, "__dict__", None) or {}).get("_ctx")
    if ctx is None or not hasattr(ctx, "register_parser_packet_fun"):
        raise HardwareError("SDK 没有 _ctx.register_parser_packet_fun, 无法观测总线帧")
    counts = {"fb": 0, "ctrl": 0, "other": 0}

    def cb(msg):
        try:
            a = int(msg.arbitration_id)
            counts["fb" if a in FOLLOWER_FB_IDS else "ctrl" if a in LEADER_CTRL_IDS else "other"] += 1
        except Exception:  # noqa: BLE001 — 绝不向 SDK 读线程抛
            pass
    ctx.register_parser_packet_fun(cb)
    try:
        clock.sleep_until(clock.now() + window_s)
    finally:
        ctx._parser_packet_fun_list = [c for c in ctx._parser_packet_fun_list if c is not cb]
    return counts


def _q_of(msg) -> np.ndarray | None:
    if msg is None or getattr(msg, "msg", None) is None:
        return None
    q = np.asarray([float(x) for x in msg.msg][:7], dtype=np.float64)
    return q if q.shape == (7,) and np.all(np.isfinite(q)) else None


def leader_q(robot, mode: str) -> np.ndarray | None:
    """主臂模式读主臂控制帧解出的关节 (get_leader_joint_angles); 受控模式读关节反馈 (get_joint_angles)。"""
    return _q_of(robot.get_leader_joint_angles() if mode == "leader" else robot.get_joint_angles())


def _deg(q) -> list:
    return [round(math.degrees(float(x)), 3) for x in q]


class LeaderProbe:
    def __init__(self, leader, follower, clock: Clock, cfg: ProbeCfg, joint_limits_rad=None,
                 confirm: Callable[[str], bool] | None = None, say: Callable[[str], None] = print):
        self.leader, self.follower, self.clock, self.cfg = leader, follower, clock, cfg
        self.lim = None if joint_limits_rad is None else np.asarray(joint_limits_rad, dtype=np.float64)
        self.confirm = confirm or (lambda prompt: input(prompt + " [Enter 继续 / q 中止] ").strip().lower() != "q")
        self.say = say
        self.rep = Report()
        self.mode = "leader"            # 读关节用哪个接口: leader (主臂控制帧) / controlled (关节反馈)
        self.left_leader_mode = False   # 发过 "退出主臂模式" 命令 -> 结束 / 中止时必须确认切回
        self.follower_gripper_m: float | None = None
        self.log: dict[str, list] = {k: [] for k in ("t", "step", "q")}

    # ---------------------------------------------------------------- 工具
    def _rec(self, step: str, q):
        if q is not None:
            self.log["t"].append(self.clock.now())
            self.log["step"].append(step)
            self.log["q"].append(np.asarray(q, dtype=np.float64).copy())

    def _gate(self, step: str, text: str):
        self.say(f"\n=== 第 {step} 步: {text}")
        if not self.confirm(f"[{step}] {text}"):
            raise _Abort(f"操作员在第 {step} 步前中止")

    def _sample_q(self, step: str, dur: float) -> np.ndarray:
        qs = []
        t_end = self.clock.now() + dur
        while self.clock.now() < t_end:
            q = leader_q(self.leader, self.mode)
            if q is not None:
                qs.append(q)
                self._rec(step, q)
            self.clock.sleep_until(self.clock.now() + 0.02)
        return np.asarray(qs)

    def _wait_bus(self, want: str, timeout: float) -> tuple[float | None, dict]:
        """等总线变成 want ("controlled" = 有关节反馈且无控制帧 / "leader" = 有控制帧且无关节反馈); -> (耗时 s 或 None, 最后计数)。"""
        t0 = self.clock.now()
        c = {}
        while self.clock.now() - t0 < timeout:
            c = observe(self.leader, self.clock)
            ok = (c["fb"] > 0 and c["ctrl"] == 0) if want == "controlled" else (c["ctrl"] > 0 and c["fb"] == 0)
            if ok:
                return self.clock.now() - t0, c
        return None, c

    def _check_target(self, q):
        if self.lim is None:
            return
        out = np.flatnonzero((q < self.lim[:, 0]) | (q > self.lim[:, 1]))
        if out.size:
            j = int(out[0])
            raise _Abort(f"对齐目标 j{j + 1}={math.degrees(q[j]):.2f} deg 在关节限位表外, 拒绝下发")

    # ---------------------------------------------------------------- 步骤
    def step0(self):
        self._gate("0", "只读: 主臂固件 / 状态 / 总线帧, 从臂读数, 主从差 (不发任何指令)")
        s = {}
        try:
            fw = self.leader.get_firmware(timeout=2.0)
            s["leader_firmware"] = getattr(fw, "msg", fw) if fw is not None else None
        except Exception as e:  # noqa: BLE001 — 主臂模式下可能不应答, 只记录
            s["leader_firmware"] = f"读取失败: {e!r}"
        try:
            st = self.leader.get_arm_status()
            s["leader_arm_status"] = None if st is None else str(getattr(st, "msg", st))
        except Exception as e:  # noqa: BLE001
            s["leader_arm_status"] = f"读取失败: {e!r}"
        s["bus"] = observe(self.leader, self.clock, 0.3)
        if s["bus"]["ctrl"] == 0:
            raise _Abort(f"主臂总线上没有主臂控制帧 ({s['bus']}): 主臂不在主臂模式 / 没上电 / 通道错, 不往下走")
        ql = leader_q(self.leader, "leader")
        qf = np.asarray(self.follower.read().q, dtype=np.float64)
        if ql is None:
            raise _Abort("读不到主臂关节 (get_leader_joint_angles)")
        self._rec("0", ql)
        try:  # 从臂夹爪开度 (只读; 第 3b 步当扳机目标)。init_effector 只建解析器不发帧
            fr = getattr(self.follower, "robot", None)
            eff = fr.init_effector(fr.OPTIONS.EFFECTOR.AGX_GRIPPER) if fr is not None else None
            gs = eff.get_gripper_status() if eff is not None else None
            self.follower_gripper_m = None if gs is None or gs.msg is None else float(gs.msg.value)
        except Exception:  # noqa: BLE001
            self.follower_gripper_m = None
        s["follower_gripper_mm"] = None if self.follower_gripper_m is None else round(self.follower_gripper_m * 1000, 1)
        s["leader_q_deg"], s["follower_q_deg"] = _deg(ql), _deg(qf)
        s["diff_deg"] = _deg(np.abs(ql - qf))
        self.rep.steps["0"] = s
        self.say(f"主臂固件 {s['leader_firmware']} | 总线 {s['bus']}\n主臂 {s['leader_q_deg']}\n从臂 {s['follower_q_deg']}\n"
                 f"主从差 {s['diff_deg']} (max {max(s['diff_deg']):.2f} deg)")

    def step1(self):
        self._gate("1", "切成受控臂 (set_follower_mode, linkage 0xFC) -> 主臂变为受控臂 (尚未使能, 关节应仍是松的)")
        q_before = leader_q(self.leader, "leader")
        t0 = self.clock.now()
        self.left_leader_mode = True
        self.leader.set_follower_mode()     # 0xFC; 0x00 = 协议 "无效" (11-19 实测不切)
        self.mode = "controlled"
        dt, c = self._wait_bus("controlled", self.cfg.switch_timeout_s)
        s = {"switch_s": None if dt is None else round(self.clock.now() - t0, 3), "bus_after": c}
        if dt is None:
            self.rep.steps["1"] = s
            raise _Abort(f"{self.cfg.switch_timeout_s}s 内总线没变成受控模式 ({c}): 固件不认 set_follower_mode / linkage 0xFC (或要重新上电)")
        q_after = leader_q(self.leader, "controlled")
        if q_before is not None and q_after is not None:
            s["jump_deg"] = _deg(np.abs(q_after - q_before))
        self._rec("1", q_after)
        self.rep.steps["1"] = s
        self.say(f"切到受控用时 {s['switch_s']} s | 总线 {c} | 切换前后关节差 {s.get('jump_deg')}")

    def step2(self):
        self._gate("2", f"使能主臂 + 原地保持 {self.cfg.hold_s:.0f} s (速度 {self.cfg.speed_percent}%) —— 手离开主臂")
        t0 = self.clock.now()
        while not self.leader.enable():
            if self.clock.now() - t0 > self.cfg.enable_timeout_s:
                raise _Abort(f"主臂 enable {self.cfg.enable_timeout_s}s 超时")
            self.clock.sleep_until(self.clock.now() + 0.05)
        self.leader.set_speed_percent(int(self.cfg.speed_percent))
        self.leader.set_motion_mode(self.leader.OPTIONS.MOTION_MODE.J)
        q0 = leader_q(self.leader, "controlled")
        if q0 is None:
            raise _Abort("使能后读不到主臂关节反馈")
        self.leader.move_j([float(x) for x in q0])
        qs = self._sample_q("2", self.cfg.hold_s)
        drift = np.abs(qs - q0).max(0) if len(qs) else np.full(7, np.nan)
        self.rep.steps["2"] = {"enable_s": round(self.clock.now() - t0 - self.cfg.hold_s, 3), "hold_drift_deg": _deg(drift)}
        self.say(f"保持期间最大漂移 {self.rep.steps['2']['hold_drift_deg']} deg")

    def step3(self):
        qf = np.asarray(self.follower.read().q, dtype=np.float64)
        self._check_target(qf)
        ql = leader_q(self.leader, "controlled")
        d = np.degrees(np.abs(qf - ql)) if ql is not None else np.full(7, np.nan)
        self._gate("3", f"主臂慢速对齐到从臂当前姿态 (最大差 {np.nanmax(d):.1f} deg, 速度 {self.cfg.speed_percent}%)")
        t0 = self.clock.now()
        self.leader.move_j([float(x) for x in qf])
        err = None
        while self.clock.now() - t0 < self.cfg.align_timeout_s:
            q = leader_q(self.leader, "controlled")
            self._rec("3", q)
            if q is not None:
                err = np.degrees(np.abs(q - qf))
                if err.max() < self.cfg.tol_deg:
                    break
            self.clock.sleep_until(self.clock.now() + 0.05)
        s = {"align_s": round(self.clock.now() - t0, 3), "final_err_deg": None if err is None else _deg(np.radians(err))}
        self.rep.steps["3"] = s
        if err is None or err.max() >= self.cfg.tol_deg:
            raise _Abort(f"{self.cfg.align_timeout_s}s 内没对齐到 {self.cfg.tol_deg} deg 以内 (最终误差 {s['final_err_deg']})")
        self.say(f"对齐用时 {s['align_s']} s, 最终误差 {s['final_err_deg']} deg")

    def step3b(self):
        if not self.cfg.try_gripper:
            return
        self._gate("3b", "试控制主臂夹爪扳机 (低力) 到从臂夹爪开度 —— 手离开扳机")
        s = {}
        try:
            eff = self.leader.init_effector(self.leader.OPTIONS.EFFECTOR.AGX_GRIPPER)
            g0 = eff.get_gripper_status()
            s["before_m"] = None if g0 is None or g0.msg is None else float(g0.msg.value)
            target = float(self.follower_gripper_m) if self.follower_gripper_m is not None else 0.04
            eff.move_gripper_m(value=target, force=self.cfg.gripper_force_n)
            self.clock.sleep_until(self.clock.now() + 2.0)
            g1 = eff.get_gripper_status()
            s["target_m"], s["after_m"] = target, None if g1 is None or g1.msg is None else float(g1.msg.value)
            s["moved"] = s["before_m"] is not None and s["after_m"] is not None and abs(s["after_m"] - s["before_m"]) > 0.003
        except Exception as e:  # noqa: BLE001 — 只是探测, 失败记录不中止
            s["error"] = repr(e)
        self.rep.steps["3b"] = s
        self.say(f"夹爪扳机: {s}")

    def step4(self):
        self._gate("4", "切回零力拖动 (set_leader_mode) —— 注意主臂会变松, 手先扶住/准备好")
        q_before = leader_q(self.leader, "controlled")
        t0 = self.clock.now()
        self.leader.set_leader_mode()
        dt, c = self._wait_bus("leader", self.cfg.switch_timeout_s)
        s = {"switch_s": None if dt is None else round(self.clock.now() - t0, 3), "bus_after": c}
        if dt is None:
            self.rep.steps["4"] = s
            raise _Abort(f"{self.cfg.switch_timeout_s}s 内没切回主臂模式 ({c}) —— 可能要重新上电 / 用厂家上位机恢复")
        self.mode = "leader"
        qs = self._sample_q("4", self.cfg.after_s)
        if q_before is not None and len(qs):
            s["jump_deg"] = _deg(np.abs(qs[0] - q_before))
            s["drift_after_deg"] = _deg(np.abs(qs - qs[0]).max(0))
        self.rep.steps["4"] = s
        self.rep.leader_mode_restored = True
        self.say(f"切回主臂模式用时 {s['switch_s']} s | 切换瞬间关节差 {s.get('jump_deg')} | 之后 {self.cfg.after_s:.0f}s 内漂移 "
                 f"{s.get('drift_after_deg')} (人推过就会大)")

    # ---------------------------------------------------------------- 主流程
    def restore(self):
        """中止 / 异常时尽力把主臂切回主臂模式 (零力拖动, 继续当主臂用)。"""
        if not self.left_leader_mode or self.rep.leader_mode_restored:
            self.rep.leader_mode_restored = True     # 没离开过主臂模式 / 第 4 步已确认切回
            return
        try:
            self.leader.set_leader_mode()
            dt, c = self._wait_bus("leader", self.cfg.switch_timeout_s)
            self.rep.leader_mode_restored = dt is not None
            self.mode = "leader" if dt is not None else self.mode
            self.say(f"[恢复] 主臂{'已切回主臂模式' if dt is not None else '没能切回主臂模式'} (总线 {c})")
        except Exception as e:  # noqa: BLE001
            self.rep.leader_mode_restored = False
            self.say(f"[恢复] set_leader_mode 失败: {e!r}")
        if not self.rep.leader_mode_restored:
            self.say("[恢复] !!! 主臂可能停在受控模式: 下次 realstack 启动会因 '两根总线都像从臂' 拒绝; 主臂重新上电 / 厂家上位机恢复主臂角色")

    def run(self) -> Report:
        try:
            for st in (self.step0, self.step1, self.step2, self.step3, self.step3b, self.step4):
                st()
            self.rep.status, self.rep.msg = "ok", "全部步骤完成"
        except _Abort as e:
            self.rep.status, self.rep.msg = "abort", str(e)
            self.say(f"[中止] {e}")
        except KeyboardInterrupt:
            self.rep.status, self.rep.msg = "interrupted", "Ctrl+C"
        except Exception as e:  # noqa: BLE001
            self.rep.status, self.rep.msg = "error", repr(e)
            self.say(f"[错误] {e!r}")
        finally:
            if self.rep.status != "ok":
                self.restore()
        return self.rep

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(self.rep.__dict__, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
        q = np.asarray(self.log["q"]) if self.log["q"] else np.zeros((0, 7))
        np.savez(out_dir / "log.npz", t=np.asarray(self.log["t"]), step=np.asarray(self.log["step"]), q=q)
        return out_dir


# ---------------------------------------------------------------------- CLI
def _leader_sdk(hw_cfg, channel: str):
    from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
    acfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=getattr(NeroFW, hw_cfg.firmware),
                                 interface=hw_cfg.can_interface, channel=channel)
    robot = AgxArmFactory.create_arm(acfg)
    robot.connect()
    return robot


def leader_probe_main(argv: list[str], leader_factory=None, follower_factory=None, clock: Clock | None = None,
                      confirm=None, out_root: Path | None = None) -> int:
    from realstack.config.loader import load_profile
    ap = argparse.ArgumentParser(prog="realstack leader-probe",
                                 description="主臂 零力拖动<->受控 切换探针 (每步 Enter 确认, q 中止; 从臂只读)")
    ap.add_argument("--profile", default="main", help="profile (用它的 hardware: 接口 / 固件 / 主臂通道 / 限位表)")
    ap.add_argument("--speed", type=int, default=ProbeCfg.speed_percent, help="主臂 move_j 速度百分比 (默认 10)")
    ap.add_argument("--hold-s", type=float, default=ProbeCfg.hold_s)
    ap.add_argument("--tol-deg", type=float, default=ProbeCfg.tol_deg, help="对齐判定 max|误差| (deg)")
    ap.add_argument("--try-gripper", action="store_true", help="第 3b 步: 试控制主臂夹爪扳机")
    a = ap.parse_args(argv)
    p = load_profile(a.profile, [])
    clock = clock or MonotonicClock()
    cfg = ProbeCfg(speed_percent=a.speed, hold_s=a.hold_s, tol_deg=a.tol_deg, try_gripper=a.try_gripper)
    lim = None
    follower = leader = None
    if follower_factory is None:
        import realstack.hw.nero  # noqa: F401
        from realstack.hw.base import arm_registry
        from realstack.hw.session import arm_extra_kwargs
        kw = arm_extra_kwargs(p)
        lim = kw.get("joint_limits_rad")
        follower = arm_registry.create(p.hardware.arm, clock=clock, cfg=p.hardware, **kw)
        follower.connect_readonly()    # 先连从臂: 通道识别时主臂必须还在主臂模式 (见 can_detect leader_bus)
    else:
        follower, lim = follower_factory(p)
    try:
        if leader_factory is None:
            from realstack.hw.nero.can_detect import resolve_leader_channel
            from realstack.hw.nero.can_sniffer import leader_bus_params
            iface, pref = leader_bus_params(p.hardware)
            leader = _leader_sdk(p.hardware, resolve_leader_channel(iface, pref))
        else:
            leader = leader_factory(p)
        probe = LeaderProbe(leader, follower, clock, cfg, joint_limits_rad=lim, confirm=confirm)
        rep = probe.run()
        out = probe.save((out_root or Path(p.logging.root)) / "leader_probe" / time.strftime("%Y%m%d_%H%M%S"))
        print(f"\n[leader-probe] {rep.status}: {rep.msg} | 主臂已恢复主臂模式={rep.leader_mode_restored} | 报告 {out}")
        return 0 if rep.status == "ok" else 1
    finally:
        try:
            follower.release()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(leader_probe_main(sys.argv[1:]))
