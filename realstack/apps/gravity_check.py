"""重力模型上机验证 (gravity-check): 从臂在固件位置控制下慢速走 ~10 个安全姿态, 每个姿态静止后采电机力矩,
与 URDF 重力模型 (realstack.dynamics.gravity) 的预测逐关节对比, 输出表格 + 结论。

对标: 机器人动力学辨识的标准第一步 "静态重力力矩验证" (Khalil & Dombre《Modeling, Identification and Control of
     Robots》ch.12 / franka_ros `gravity` 与实测 tau_J 对比 / ros2_control gravity-compensation 上机核验):
     多个静止姿态 tau_meas ≈ G(q), 用逐关节 RMS 误差与最小二乘比例 k 判模型可用性。
差异: 只用固件位置控制 (move_cpv 逐关节, 不进 MIT); 姿态只取从臂真走过的帧 (calib/gravity_check_poses.yaml, 由
     --make-poses 从采集数据集生成并带出处), 另加 SDK MDH 正运动学的离桌高度过滤 + 路径检查; 行程 pose->SAFE_HOME->
     下一个 (相邻 <= 25 deg 直达); 速度临时 15%, finally 恢复 profile 值; 到位判据沿用 HomeMover 逐轴读数;
     超时 / Ctrl+C 立即停发运动, 并把目标冻结在当前读数 (固件位置保持), 不回 home, 只 release (绝不 disconnect)。
     夹爪全程不发指令 (保持当前开口), 每个姿态记录开口。模型缺失 (realstack.dynamics 未合入 / URDF 未下载) 时
     照常采集落盘, 之后用 --compare <run_dir> 离线重算。
     另做末端 payload 拟合 (经典 "惯性参数线性" 辨识的最小子集, 同 Khalil ch.12 的 base-parameter 思路):
     link7 上点质量的重力矩对 (m, m*cx, m*cy, m*cz) 线性, 用 j2..j7 x 全部姿态的残差 tau_meas - tau_bare 最小二乘
     (可选 --fit-offsets 加逐关节常数偏置), 默认 / 拟合两套 payload 各给一次判据, 结果存 fitted_payload.yaml。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from realstack.control.home import HomeMover
from realstack.core.clock import Clock, MonotonicClock
from realstack.core.errors import ConfigError, HardwareError

POSES_FILE = Path(__file__).resolve().parents[1] / "calib" / "gravity_check_poses.yaml"
from realstack.config.loader import DEFAULT_PROFILE  # noqa: E402  (= collect_software_fast)

# ---- 判据 (任务书定) ----
RMS_ABS_FLOOR_NM = 0.5      # 逐关节 RMS 误差阈值下限
RMS_REL = 0.15              # 或 |tau_model| RMS 的 15%, 取大
RATIO_MIN_MODEL_NM = 0.3    # |tau_model| 小于此值的姿态不参与比值平均 (避免除以 ~0)
MIN_POSES_FOR_VERDICT = 3

# ---- 安全几何 (SDK MDH 正运动学, 基座系 z 向上, m) ----
# pyAgxArm/api/constants.py ROBOT_MDH_PRESET["nero"]: (d, a, alpha, theta_offset), 单位 m / rad。
NERO_MDH = (
    (0.138, 0.0, 0.0, 0.0),
    (0.0, 0.0, math.pi / 2, math.pi),
    (0.31, 0.0, math.pi / 2, math.pi),
    (0.0, 0.0, math.pi / 2, math.pi),
    (0.27001, 0.0, math.pi / 2, math.pi / 2),
    (0.0, 0.0, math.pi / 2, math.pi / 2),
    (0.0235, 0.0, math.pi / 2, 0.0),
)
IDX_ELBOW, IDX_WRIST, IDX_FLANGE = 2, 4, 6
POSE_FLOOR_M = 0.25          # 姿态: 法兰 / 腕心 z 下限 (v8 抓取最低法兰 z ~ 0.14, 留 >= 11 cm)
PATH_FLOOR_M = 0.20          # 行程中途: 法兰 / 腕心 z 下限
ELBOW_FLOOR_M = 0.05         # 肘 z 下限 (SAFE_HOME 肘 z = 0.08, 数据集最低 0.080)
LIMIT_MARGIN_DEG = 1.5   # 11-11: 限位表 = 固件实际限位 (j6 上限 55, p08 j6=53.17 为采集时真实到过), 3 -> 1.5


def nero_fk_points(q_rad) -> np.ndarray:
    """MDH 正运动学 (= pyAgxArm fk_from_mdh 逐 link 同式) -> (7,3) 各 link 坐标系原点 (m)。"""
    T = np.eye(4)
    out = np.zeros((7, 3))
    for i, ((d, a, al, off), qi) in enumerate(zip(NERO_MDH, np.asarray(q_rad, dtype=np.float64))):
        th = qi + off
        ca, sa, ct, st = math.cos(al), math.sin(al), math.cos(th), math.sin(th)
        L = np.array([[ct, -st, 0.0, a], [ca * st, ca * ct, -sa, -sa * d],
                      [sa * st, sa * ct, ca, ca * d], [0.0, 0.0, 0.0, 1.0]])
        T = T @ L
        out[i] = T[:3, 3]
    return out


def height_problems(q_rad, floor_m: float) -> list[str]:
    p = nero_fk_points(q_rad)
    bad = []
    for name, idx, fl in (("法兰", IDX_FLANGE, floor_m), ("腕心", IDX_WRIST, floor_m), ("肘", IDX_ELBOW, ELBOW_FLOOR_M)):
        if p[idx, 2] < fl:
            bad.append(f"{name} z={p[idx, 2]:.3f} m < {fl:.2f}")
    return bad


def leg_paths(q0, q1, n: int = 30) -> list[np.ndarray]:
    """行程近似: 关节空间直线 + 等角速度 (move_cpv 各关节各走各的, 小行程关节先到) 两种, 各 n 个中间点。"""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    d = q1 - q0
    out = [q0 + d * s for s in np.linspace(0.0, 1.0, n)]
    m = float(np.max(np.abs(d)))
    if m > 0:
        for s in np.linspace(0.0, m, n):
            out.append(q0 + np.sign(d) * np.minimum(np.abs(d), s))
    return out


def path_problems(q0, q1) -> list[str]:
    for q in leg_paths(q0, q1):
        bad = height_problems(q, PATH_FLOOR_M)
        if bad:
            return [f"途经 {np.round(np.degrees(q), 1).tolist()}: " + "; ".join(bad)]
    return []


# ---------------------------------------------------------------- 姿态文件

@dataclass(frozen=True)
class PoseSpec:
    name: str
    q: np.ndarray          # (7,) rad
    source: dict


def load_poses(path=POSES_FILE) -> list[PoseSpec]:
    try:
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"无法读取姿态文件 {path}: {e}") from e
    if not isinstance(d, dict) or d.get("unit") != "deg" or not isinstance(d.get("poses"), list):
        raise ConfigError(f"{path}: 需要 unit: deg + poses 列表")
    out = []
    for i, p in enumerate(d["poses"]):
        q = np.asarray(p.get("q"), dtype=np.float64)
        if q.shape != (7,) or not np.all(np.isfinite(q)):
            raise ConfigError(f"{path}: 第 {i} 个姿态 q 应为 7 个有限数 (deg), 得到 {p.get('q')!r}")
        out.append(PoseSpec(str(p.get("name", f"p{i:02d}")), np.radians(q), dict(p.get("source") or {})))
    if not out:
        raise ConfigError(f"{path}: 姿态列表为空")
    return out


def max_joint_deg(a, b) -> float:
    return float(np.degrees(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))))


@dataclass(frozen=True)
class Leg:
    target: np.ndarray        # rad
    label: str
    pose_index: int | None    # None = 途经 SAFE_HOME (不测量)


def plan_legs(poses: list[PoseSpec], direct_max_deg: float = 25.0) -> list[Leg]:
    """pose0 = SAFE_HOME。之后每个姿态: 与上一个停点最大关节差 <= direct_max_deg 直达, 否则先回 SAFE_HOME
    (上一个停点就是 SAFE_HOME 时不重复)。不含结尾回 home (由运行流程单独询问)。"""
    home = poses[0].q
    legs = [Leg(home, f"{poses[0].name} (SAFE_HOME)", 0)]
    prev = home
    for i in range(1, len(poses)):
        q = poses[i].q
        if max_joint_deg(prev, q) > direct_max_deg and max_joint_deg(prev, home) > 1e-6:
            legs.append(Leg(home, "SAFE_HOME (途经)", None))
            prev = home
        legs.append(Leg(q, poses[i].name, i))
        prev = q
    return legs


def validate_poses(poses: list[PoseSpec], q_home, limits_rad, margin_deg: float = LIMIT_MARGIN_DEG,
                   direct_max_deg: float = 25.0) -> list[str]:
    """-> 问题列表 (空 = 可以跑)。pose0 必须 = SAFE_HOME (它本身在固件限位外, 只有 move_cpv 能到, 豁免限位检查);
    其余姿态须在限位内留 margin, FK 高度过地板, 计划中每段行程过路径地板。"""
    probs = []
    if max_joint_deg(poses[0].q, q_home) > 0.05:
        probs.append(f"第 0 个姿态 {poses[0].name} 不是 SAFE_HOME (差 {max_joint_deg(poses[0].q, q_home):.2f} deg)")
    lim = np.asarray(limits_rad, dtype=np.float64)
    m = math.radians(margin_deg)
    for i, p in enumerate(poses[1:], start=1):
        for j in range(7):
            if not (lim[j, 0] + m <= p.q[j] <= lim[j, 1] - m):
                probs.append(f"{p.name}: j{j + 1}={math.degrees(p.q[j]):.2f} deg 不在限位 "
                             f"[{math.degrees(lim[j, 0]):.2f}, {math.degrees(lim[j, 1]):.2f}] 内留 {margin_deg} deg")
        probs += [f"{p.name}: {b}" for b in height_problems(p.q, POSE_FLOOR_M)]
    prev = None
    for leg in plan_legs(poses, direct_max_deg):
        if prev is not None:
            probs += [f"行程 -> {leg.label}: {b}" for b in path_problems(prev, leg.target)]
        prev = leg.target
    return probs


# ---------------------------------------------------------------- 运行

@dataclass
class CheckCfg:
    speed_percent: int = 15
    settle_s: float = 2.0
    sample_s: float = 2.0
    sample_hz: float = 50.0
    tol_deg: float = 1.5
    move_timeout_s: float = 60.0
    direct_max_deg: float = 25.0
    auto: bool = False


@dataclass
class PoseRecord:
    index: int
    name: str
    q_target: np.ndarray          # rad
    approach_dir: np.ndarray      # (7,) int: 最后一段行程各关节运动方向 (+1/-1/0, |d|<0.2 deg 记 0)
    t: np.ndarray                 # (S,)
    q: np.ndarray                 # (S,7) rad
    tau: np.ndarray               # (S,7) N·m
    g: np.ndarray                 # (S,) m (夹爪读不到 = nan)
    read_fail: int = 0
    source: dict = field(default_factory=dict)

    @property
    def q_med(self) -> np.ndarray:
        return np.median(self.q, axis=0) if len(self.q) else np.full(7, np.nan)

    @property
    def tau_med(self) -> np.ndarray:
        return np.median(self.tau, axis=0) if len(self.tau) else np.full(7, np.nan)

    @property
    def tau_std(self) -> np.ndarray:
        return np.std(self.tau, axis=0) if len(self.tau) else np.full(7, np.nan)

    @property
    def g_med(self) -> float:
        v = self.g[np.isfinite(self.g)] if len(self.g) else self.g
        return float(np.median(v)) if len(v) else float("nan")


@dataclass
class RunResult:
    status: str                   # ok | timeout | interrupted | stopped | error
    message: str
    records: list[PoseRecord]


class _Stop(Exception):
    pass


def _deg(q) -> str:
    return " ".join(f"{math.degrees(float(x)):8.2f}" for x in q)


def _freeze(arm, say) -> None:
    """停发后续运动, 并把各关节目标设为当前读数: 已发出的 move_cpv 不会再走完 (固件位置保持在这里)。"""
    try:
        q = np.asarray(arm.read().q, dtype=np.float64)
        for j in range(1, 8):
            arm.move_cpv(j, float(q[j - 1]))
        say(f"[gravity] 已冻结在当前位置: {_deg(q)} (deg)")
    except Exception as e:  # noqa: BLE001 — 冻结失败也不能再抛, 臂交给急停
        say(f"[gravity] 冻结目标失败 ({e!r}); 臂可能仍在走向上一个目标, 必要时拍急停")


def _approach(start, target) -> np.ndarray:
    d = np.degrees(np.asarray(target, dtype=np.float64) - np.asarray(start, dtype=np.float64))
    return np.where(np.abs(d) < 0.2, 0, np.sign(d)).astype(np.int8)


def _sample(arm, gripper, clock: Clock, cfg: CheckCfg):
    dt = 1.0 / cfg.sample_hz
    t0 = clock.now()
    ts, qs, taus, gs = [], [], [], []
    fails = 0
    nxt = t0
    while True:
        now = clock.now()
        if now - t0 >= cfg.sample_s:
            break
        try:
            tau = np.asarray(arm.read_motor_torques(), dtype=np.float64)
            q = np.asarray(arm.read().q, dtype=np.float64)
            ts.append(now - t0)
            taus.append(tau[:7])
            qs.append(q[:7])
            g = float("nan")
            if gripper is not None:
                try:
                    g = float(gripper.read())
                except Exception:  # noqa: BLE001 — 夹爪只记录, 读不到记 nan
                    pass
            gs.append(g)
        except Exception:  # noqa: BLE001 — 本拍丢弃, 计数
            fails += 1
        nxt += dt
        clock.sleep_until(nxt)  # 迟到时立即返回; nxt 单调增, FakeClock 下也必然前进
    z = np.zeros((0, 7))
    return (np.asarray(ts), np.asarray(qs) if qs else z, np.asarray(taus) if taus else z,
            np.asarray(gs, dtype=np.float64), fails)


def run_check(arm, gripper, poses: list[PoseSpec], cfg: CheckCfg, clock: Clock, restore_speed: int,
              ask: Callable[[str], str] = input, say: Callable[[str], None] = print,
              records: list[PoseRecord] | None = None) -> RunResult:
    """走完计划并在每个测量姿态采样。只发 move_cpv (经 HomeMover) + set_speed_percent; 夹爪不发指令。
    records: 调用方传入的列表会被就地追加, 意外异常向上抛时已测姿态也不丢。"""
    records = [] if records is None else records
    legs = plan_legs(poses, cfg.direct_max_deg)
    n_meas = sum(1 for lg in legs if lg.pose_index is not None)
    setp = getattr(arm, "set_speed_percent", None)
    status, msg = "ok", ""
    moving = False

    def confirm(prompt: str) -> None:
        if cfg.auto:
            return
        r = ask(prompt + " [Enter=执行 / q=结束] ").strip().lower()
        if r in ("q", "quit", "n", "no"):
            raise _Stop()

    def move(target, label: str) -> np.ndarray:
        nonlocal moving
        start = np.asarray(arm.read().q, dtype=np.float64)
        say(f"[gravity] 目标 {label}: {_deg(target)} (deg); 最大关节行程 {max_joint_deg(start, target):.1f} deg")
        confirm(f"[gravity] 移到 {label}?")
        moving = True
        hm = HomeMover(arm, None, 0.0, clock, tol_rad=math.radians(cfg.tol_deg), timeout_s=cfg.move_timeout_s)
        res = hm.go(target, None)
        moving = False
        if getattr(hm, "resends", 0):
            say(f"[gravity] 注意: {label} 期间有关节停住未动, 重发 cpv {hm.resends} 次 (疑似 CAN 丢帧)")
        if not res.reached:
            say(f"[gravity] 未到位: {label} 最大误差 {math.degrees(res.max_err_rad):.2f} deg "
                f"(超时 {cfg.move_timeout_s:.0f} s), 逐轴误差 {_deg(res.per_joint_err)}")
            _freeze(arm, say)
            raise TimeoutError(label)
        return start

    if setp is not None:
        setp(int(cfg.speed_percent))
    try:
        k = 0
        for leg in legs:
            start = move(leg.target, leg.label)
            if leg.pose_index is None:
                continue
            k += 1
            p = poses[leg.pose_index]
            say(f"[gravity] [{k}/{n_meas}] 到位 {p.name}; 静置 {cfg.settle_s:.1f} s 后采样 {cfg.sample_s:.1f} s ...")
            clock.sleep_until(clock.now() + cfg.settle_s)
            ts, qs, taus, gs, fails = _sample(arm, gripper, clock, cfg)
            rec = PoseRecord(leg.pose_index, p.name, p.q.copy(), _approach(start, leg.target), ts, qs, taus, gs,
                             fails, dict(p.source))
            records.append(rec)
            say(f"[gravity]   样本 {len(ts)} (失败 {fails}); tau 中位数 "
                + " ".join(f"{x:+7.2f}" for x in rec.tau_med) + " Nm")
            if len(taus) >= 5 and float(np.max(np.std(taus, axis=0))) == 0.0:
                say("[gravity]   [警告] 本姿态 7 个关节力矩读数全程一个值都没变 -> 可能是 SDK 缓存帧冻住 (CAN 卡住?)")
        if not cfg.auto:
            r = ask("[gravity] 全部姿态完成。回 SAFE_HOME? [Enter=回 / n=留在原地] ").strip().lower()
            go_home = r not in ("n", "no", "q")
        else:
            go_home = True
        if go_home:
            move(poses[0].q, "SAFE_HOME (结束)")
            msg = "完成, 已回 SAFE_HOME"
        else:
            msg = "完成, 臂留在最后一个姿态"
    except _Stop:
        status, msg = "stopped", "操作员结束: 后续运动未发出, 臂停在当前位置"
    except TimeoutError as e:
        status, msg = "timeout", f"移到 {e} 超时未到位: 序列已停止, 臂冻结在当前位置 (未回 home)"
    except KeyboardInterrupt:
        if moving:
            _freeze(arm, say)
        status, msg = "interrupted", "Ctrl+C: 停发运动, 臂由固件位置保持在当前位置"
    except HardwareError as e:
        if moving:
            _freeze(arm, say)
        status, msg = "error", f"硬件错误: {e}"
    finally:
        if setp is not None:
            try:
                setp(int(restore_speed))
            except Exception as e:  # noqa: BLE001 — 恢复失败只提示, 不掩盖原异常
                say(f"[gravity] 恢复 speed_percent={restore_speed} 失败: {e!r}")
    say(f"[gravity] {msg}")
    return RunResult(status, msg, records)


# ---------------------------------------------------------------- 落盘 / 对比

def save_samples(out_dir: Path, res: RunResult, meta: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    R = res.records
    arrs: dict = {
        "names": np.asarray([r.name for r in R], dtype=str),
        "pose_index": np.asarray([r.index for r in R], dtype=np.int64),
        "q_target": np.asarray([r.q_target for r in R]).reshape(-1, 7),
        "q_med": np.asarray([r.q_med for r in R]).reshape(-1, 7),
        "tau_med": np.asarray([r.tau_med for r in R]).reshape(-1, 7),
        "tau_std": np.asarray([r.tau_std for r in R]).reshape(-1, 7),
        "gripper_m": np.asarray([r.g_med for r in R], dtype=np.float64),
        "approach_dir": np.asarray([r.approach_dir for r in R], dtype=np.int8).reshape(-1, 7),
        "n_samples": np.asarray([len(r.t) for r in R], dtype=np.int64),
        "read_fail": np.asarray([r.read_fail for r in R], dtype=np.int64),
        "meta_json": np.asarray(json.dumps({**meta, "status": res.status, "message": res.message,
                                            "sources": [r.source for r in R]}, ensure_ascii=False)),
    }
    for i, r in enumerate(R):
        arrs[f"raw{i}_t"] = r.t
        arrs[f"raw{i}_q"] = r.q
        arrs[f"raw{i}_tau"] = r.tau
        arrs[f"raw{i}_g"] = r.g
    path = out_dir / "samples.npz"
    np.savez(path, **arrs)
    return path


@dataclass
class JointStats:
    n: int
    rms_meas: float
    rms_model: float
    rms_err: float
    threshold: float
    mean_ratio: float
    k0: float          # tau_meas ≈ k0 * tau_model (过原点)
    k: float           # tau_meas ≈ k * tau_model + b
    b: float
    ok: bool


def joint_stats(meas, model) -> JointStats:
    m = np.asarray(meas, dtype=np.float64)
    p = np.asarray(model, dtype=np.float64)
    ok_ = np.isfinite(m) & np.isfinite(p)
    m, p = m[ok_], p[ok_]
    n = len(m)
    if n == 0:
        nan = float("nan")
        return JointStats(0, nan, nan, nan, nan, nan, nan, nan, nan, False)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
    rms_err = rms(m - p)
    thr = max(RMS_ABS_FLOOR_NM, RMS_REL * rms(p))
    big = np.abs(p) >= RATIO_MIN_MODEL_NM
    mean_ratio = float(np.mean(m[big] / p[big])) if np.any(big) else float("nan")
    spp = float(np.dot(p, p))
    k0 = float(np.dot(m, p) / spp) if spp > 1e-12 else float("nan")
    if n >= 2 and float(np.var(p)) > 1e-12:
        A = np.stack([p, np.ones(n)], axis=1)
        (k, b), *_ = np.linalg.lstsq(A, m, rcond=None)
        k, b = float(k), float(b)
    else:
        k = b = float("nan")
    return JointStats(n, rms(m), rms(p), rms_err, thr, mean_ratio, k0, k, b, bool(rms_err < thr))


def verdict(stats: list[JointStats], n_poses: int) -> str:
    if n_poses < MIN_POSES_FOR_VERDICT:
        return f"结论: 样本不足 (只有 {n_poses} 个姿态, 至少 {MIN_POSES_FOR_VERDICT} 个), 不下结论"
    bad = [f"j{j + 1}" for j, s in enumerate(stats) if not s.ok]
    if not bad:
        return f"结论: 模型可用 (7/7 关节 RMS 误差 < max({RMS_ABS_FLOOR_NM} Nm, {RMS_REL:.0%} x 模型 RMS))"
    return f"结论: 需要参数辨识 (未达标: {' '.join(bad)}; 判据 RMS 误差 < max({RMS_ABS_FLOOR_NM} Nm, {RMS_REL:.0%} x 模型 RMS))"


def load_model(payload_file=None):
    """-> (model | None, 原因)。缺 realstack.dynamics / URDF 时降级为只采集。
    payload_file: fitted_payload.yaml (上一次拟合结果) 代替默认夹爪 payload 作为 "默认" 模型。"""
    try:
        from realstack.dynamics.gravity import load_default_model
    except ImportError as e:
        return None, f"realstack.dynamics 不可用 ({e})"
    try:
        if payload_file is not None:
            return load_default_model(payload=load_fitted_payload(payload_file)), ""
        return load_default_model(), ""
    except FileNotFoundError as e:
        return None, f"URDF 未就位 ({e})"
    except Exception as e:  # noqa: BLE001 — 模型问题不能毁掉这次采集
        return None, f"模型加载失败 ({e!r})"


def model_torques(model, q_med) -> np.ndarray:
    q_med = np.asarray(q_med, dtype=np.float64).reshape(-1, 7)
    out = np.full(q_med.shape, np.nan)
    for i, q in enumerate(q_med):
        if np.all(np.isfinite(q)):
            out[i] = np.asarray(model.torque(q), dtype=np.float64)[:7]
    return out


def _f(x: float, w: int, prec: int) -> str:
    return f"{x:{w}.{prec}f}" if math.isfinite(x) else " " * (w - 1) + "-"


def report(out_dir: Path, names, q_med, tau_meas, tau_model, approach, tau_std, model_note: str = "",
           say: Callable[[str], None] = print, extra_lines: list[str] | None = None) -> str:
    """写 table.csv + summary.txt 并打印; tau_model 为 None = 模型缺失 (只列实测)。返回 (默认 payload 的) 结论行。
    extra_lines (payload 拟合段) 接在最后。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    N = len(names)
    has_model = tau_model is not None
    P = np.asarray(tau_model, dtype=np.float64) if has_model else np.full((N, 7), np.nan)
    lines = []
    with open(out_dir / "table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pose", "name", "joint", "q_deg", "tau_meas_nm", "tau_model_nm", "diff_nm", "ratio",
                    "approach_dir", "tau_std_nm"])
        for i in range(N):
            lines.append(f"--- [{i}] {names[i]} ---")
            lines.append("  关节    q(deg)   实测tau   模型tau     差值     比值  来向  std")
            for j in range(7):
                m, p = float(tau_meas[i, j]), float(P[i, j])
                diff = m - p
                ratio = m / p if abs(p) >= RATIO_MIN_MODEL_NM else float("nan")
                qd = math.degrees(float(q_med[i, j]))
                ad = int(approach[i, j])
                w.writerow([i, names[i], j + 1, f"{qd:.3f}", f"{m:.4f}", "" if not has_model else f"{p:.4f}",
                            "" if not has_model else f"{diff:.4f}", "" if not math.isfinite(ratio) else f"{ratio:.4f}",
                            ad, f"{float(tau_std[i, j]):.4f}"])
                lines.append(f"  j{j + 1}  {qd:9.2f} {m:9.3f} {_f(p, 9, 3)} {_f(diff, 9, 3)} {_f(ratio, 8, 2)}  {ad:+d}  "
                             f"{float(tau_std[i, j]):.3f}")
    lines.append("")
    if has_model:
        stats = [joint_stats(np.asarray(tau_meas)[:, j], P[:, j]) for j in range(7)]
        lines.append("=== 逐关节汇总 (Nm) ===")
        lines.append("  关节  n  实测RMS  模型RMS  误差RMS   阈值  平均比值   k0(过原点)   k      b    达标")
        for j, s in enumerate(stats):
            flag = "OK" if s.ok else "XX"
            lines.append(f"  j{j + 1} {s.n:3d} {_f(s.rms_meas, 8, 3)} {_f(s.rms_model, 8, 3)} {_f(s.rms_err, 8, 3)} "
                         f"{_f(s.threshold, 6, 2)} {_f(s.mean_ratio, 8, 2)} {_f(s.k0, 10, 3)} {_f(s.k, 7, 3)} "
                         f"{_f(s.b, 7, 3)}   {flag}")
        neg = [f"j{j + 1}" for j, s in enumerate(stats) if math.isfinite(s.k0) and s.k0 < 0]
        if neg:
            lines.append(f"  [注意] {' '.join(neg)} 的 k0 < 0: 实测与模型反号 -> 先查 SDK 力矩符号约定, 再谈辨识")
        concl = verdict(stats, N)
    else:
        concl = (f"结论: 模型不可用 ({model_note}); 实测已落盘, 模型就位后跑 "
                 f"python -m realstack gravity-check --compare {out_dir}")
    lines.append(concl)
    lines += extra_lines or []
    text = "\n".join(lines)
    say(text)
    (out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return concl


def analyze(out_dir: Path, names, q_med, tau_meas, approach, tau_std, model, model_note: str = "",
            fit_offsets: bool = False, say: Callable[[str], None] = print) -> str:
    """对比 (默认 payload 模型) + 末端 payload 拟合段 + fitted_payload.yaml。返回默认 payload 的结论行。"""
    q_med = np.asarray(q_med, dtype=np.float64).reshape(-1, 7)
    tau_meas = np.asarray(tau_meas, dtype=np.float64).reshape(-1, 7)
    P = None
    if model is not None:
        try:
            P = model_torques(model, q_med)
        except Exception as e:  # noqa: BLE001 — 实测已落盘, 模型出错只降级
            model_note = f"模型计算出错 ({e!r})"
    extra: list[str] = []
    if P is not None:
        try:
            fit = fit_payload(q_med, tau_meas, fit_offsets=fit_offsets)
        except Exception as e:  # noqa: BLE001 — 拟合失败 (样本不足 / 无 payload API) 不影响主对比
            extra = ["", f"[payload 拟合] 跳过: {e}"]
        else:
            extra = payload_fit_lines(fit, tau_meas, P, getattr(model, "payload", None))
            save_fitted_payload(Path(out_dir) / "fitted_payload.yaml", fit, str(Path(out_dir).resolve()))
            extra.append(f"  拟合结果已存 {Path(out_dir) / 'fitted_payload.yaml'} (load_fitted_payload 读回 Payload)")
    return report(Path(out_dir), list(names), q_med, tau_meas, P, approach, tau_std, model_note, say, extra)


def compare_run(run_dir: Path, model=None, model_note: str = "", say: Callable[[str], None] = print,
                fit_offsets: bool = False) -> str:
    """离线: 读 samples.npz, 用 (当前) 模型重算对比 + payload 拟合, 覆盖写 table.csv / summary.txt / fitted_payload.yaml。"""
    z = np.load(Path(run_dir) / "samples.npz", allow_pickle=False)
    if model is None and not model_note:
        model, model_note = load_model()
    return analyze(Path(run_dir), [str(x) for x in z["names"]], z["q_med"], z["tau_med"], z["approach_dir"],
                   z["tau_std"], model, model_note, fit_offsets, say)


# ---------------------------------------------------------------- 末端 payload 拟合

FIT_JOINTS = (1, 2, 3, 4, 5, 6)   # 0-based: j2..j7 (j1 竖直轴, 基座水平时不受重力)


@dataclass
class PayloadFit:
    mass_kg: float
    com_xyz_m: np.ndarray       # link7 系; |m| ~ 0 时 nan
    theta: np.ndarray           # (4,) = (m, m*cx, m*cy, m*cz)
    offsets_nm: np.ndarray      # (7,) 逐关节偏置 (未拟合 = 0)
    fit_offsets: bool
    tau_fit: np.ndarray         # (N,7) 裸臂 + 拟合 payload (+ 偏置)
    tau_bare: np.ndarray        # (N,7) 裸臂 (payload=None)
    n_poses: int
    rank: int
    cond: float


def payload_basis(q_med) -> tuple[np.ndarray, np.ndarray]:
    """-> (tau_bare (N,7), B (N,7,4))。末端 (link7) 点质量的重力矩对 (m, m*cx, m*cy, m*cz) 线性:
    B[...,0] = 单位质量放 link7 原点的力矩; B[...,1+i] = 单位质量放 e_i 处 - 放原点 (= m*c_i 的系数)。
    只用 dynamics 公开 API (load_default_model(payload=...))。"""
    from realstack.dynamics.gravity import Payload, load_default_model
    bare = load_default_model(payload=None)
    m0 = load_default_model(payload=Payload(1.0, (0.0, 0.0, 0.0)))
    me = [load_default_model(payload=Payload(1.0, tuple(float(x) for x in np.eye(3)[i]))) for i in range(3)]
    q_med = np.asarray(q_med, dtype=np.float64).reshape(-1, 7)
    N = len(q_med)
    tb = np.zeros((N, 7))
    B = np.zeros((N, 7, 4))
    for n, q in enumerate(q_med):
        tb[n] = bare.torque(q)
        t0 = m0.torque(q)
        B[n, :, 0] = t0 - tb[n]
        for i in range(3):
            B[n, :, 1 + i] = me[i].torque(q) - t0
    return tb, B


def fit_payload(q_med, tau_meas, fit_offsets: bool = False) -> PayloadFit:
    """最小二乘: tau_meas - tau_bare ≈ B·theta (+ 逐关节常数偏置), 只用 j2..j7, 全部有效姿态叠起来。"""
    q_med = np.asarray(q_med, dtype=np.float64).reshape(-1, 7)
    tau_meas = np.asarray(tau_meas, dtype=np.float64).reshape(-1, 7)
    ok = np.all(np.isfinite(q_med), axis=1) & np.all(np.isfinite(tau_meas), axis=1)
    N = int(ok.sum())
    if N < MIN_POSES_FOR_VERDICT:
        raise ValueError(f"有效姿态 {N} < {MIN_POSES_FOR_VERDICT}, 不拟合")
    J = list(FIT_JOINTS)
    tb, B = payload_basis(q_med[ok])
    r = (tau_meas[ok] - tb)[:, J].reshape(-1)                         # (N*6,)
    A = B[:, J, :].reshape(-1, 4)                                     # (N*6, 4)
    if fit_offsets:
        A = np.hstack([A, np.tile(np.eye(len(J)), (N, 1))])          # 每关节一个常数偏置
    sol, _, rank, sv = np.linalg.lstsq(A, r, rcond=None)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    theta = sol[:4]
    offs = np.zeros(7)
    if fit_offsets:
        offs[J] = sol[4:]
    m = float(theta[0])
    com = theta[1:] / m if abs(m) > 1e-3 else np.full(3, np.nan)
    tb_all, B_all = payload_basis(q_med)
    tau_fit = tb_all + B_all @ theta + offs[None, :]
    return PayloadFit(m, com, theta, offs, fit_offsets, tau_fit, tb_all, N, int(rank), cond)


def payload_fit_lines(fit: PayloadFit, tau_meas, tau_default, ref_payload=None) -> list[str]:
    """ref_payload: 对比模型实际用的 payload (--payload 时是读回的拟合值), None = 默认夹爪。"""
    from realstack.dynamics.gravity import DEFAULT_GRIPPER_PAYLOAD
    D = ref_payload if ref_payload is not None else DEFAULT_GRIPPER_PAYLOAD
    tau_meas = np.asarray(tau_meas, dtype=np.float64)
    N = len(tau_meas)
    sd = [joint_stats(tau_meas[:, j], tau_default[:, j]) for j in range(7)]
    sb = [joint_stats(tau_meas[:, j], fit.tau_bare[:, j]) for j in range(7)]
    sf = [joint_stats(tau_meas[:, j], fit.tau_fit[:, j]) for j in range(7)]
    c = fit.com_xyz_m
    L = ["", "=== 末端 payload 拟合 (link7 系点质量, 最小二乘, j2..j7 x 全部姿态"
         + (" + 逐关节偏置" if fit.fit_offsets else "") + ") ===",
         f"  对比模型 payload ({'默认夹爪' if D == DEFAULT_GRIPPER_PAYLOAD else '--payload'}): {D.mass_kg:.3f} kg @ ({D.com_xyz_m[0]:+.4f}, {D.com_xyz_m[1]:+.4f}, {D.com_xyz_m[2]:+.4f}) m",
         f"  拟合 payload: {fit.mass_kg:.3f} kg @ ({_f(c[0], 7, 4)}, {_f(c[1], 7, 4)}, {_f(c[2], 7, 4)}) m"
         f"   (姿态 {fit.n_poses}, 秩 {fit.rank}, 条件数 {fit.cond:.1f})"]
    if fit.mass_kg <= 0:
        L.append("  [注意] 拟合质量 <= 0: 不物理 -> 残差不是末端质量能解释的 (符号 / 摩擦 / 连杆参数), 别用这个结果")
    elif fit.mass_kg > 3.0:
        L.append("  [注意] 拟合质量 > 3 kg: 不合理, 多半是连杆参数或力矩刻度问题")
    if fit.fit_offsets:
        L.append("  逐关节偏置 (Nm): " + " ".join(f"j{j + 1} {fit.offsets_nm[j]:+.3f}" for j in FIT_JOINTS))
    L.append("  误差RMS (Nm):  关节    裸臂  默认payload  拟合payload")
    for j in range(7):
        L.append(f"                 j{j + 1} {_f(sb[j].rms_err, 8, 3)} {_f(sd[j].rms_err, 12, 3)} {_f(sf[j].rms_err, 12, 3)}")
    L.append(verdict(sd, N).replace("结论:", "结论 (默认 payload):", 1))
    L.append(verdict(sf, N).replace("结论:", "结论 (拟合 payload, 样本内拟合, 偏乐观):", 1))
    return L


def save_fitted_payload(path: Path, fit: PayloadFit, source_run: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "mass_kg": round(fit.mass_kg, 5),
        "com_xyz_m": [round(float(x), 5) for x in fit.com_xyz_m],
        "parent_link": None,
        "fit": {"source_run": source_run, "n_poses": fit.n_poses, "joints": [j + 1 for j in FIT_JOINTS],
                "fit_offsets": fit.fit_offsets, "offsets_nm": [round(float(x), 4) for x in fit.offsets_nm],
                "theta_m_mc": [round(float(x), 6) for x in fit.theta], "rank": fit.rank,
                "cond": round(fit.cond, 2)},
    }
    head = ("# gravity-check 拟合的末端集中质量 (link7 系, 同 realstack.dynamics.gravity.Payload); 读回:\n"
            "# realstack.apps.gravity_check.load_fitted_payload(path) -> load_default_model(payload=...)\n")
    path.write_text(head + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, default_flow_style=None),
                    encoding="utf-8")


def load_fitted_payload(path):
    """fitted_payload.yaml -> realstack.dynamics.gravity.Payload。"""
    from realstack.dynamics.gravity import Payload
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    com = tuple(float(x) for x in d["com_xyz_m"])
    if not all(math.isfinite(x) for x in com):
        raise ConfigError(f"{path}: com_xyz_m 非有限 (拟合质量 ~0?)")
    return Payload(float(d["mass_kg"]), com, d.get("parent_link"))


# ---------------------------------------------------------------- 姿态生成 (--make-poses)

DATASETS = ("realstack_collect_software_fast", "pick_pink_sponge_v8")
FEATURE_W = np.array([0.0, 1.0, 0.5, 1.0, 0.5, 1.0, 0.0])  # j2/j4/j6 主, j3/j5 次; j1 不影响重力, j7 很小


def _load_follower_frames(data_root: Path):
    """-> list[(dataset, episode, frame, q_deg(7,))]。两个数据集 observation.state[0:7] 都是从臂关节 deg
    (state[7] 夹爪 mm, [8:16] 补零); 已核: 首帧 = SAFE_HOME deg。"""
    import pandas as pd
    out = []
    for ds in DATASETS:
        files = sorted((data_root / ds / "data" / "chunk-000").glob("episode_*.parquet"))
        for fp in files:
            df = pd.read_parquet(fp, columns=["observation.state", "episode_index", "frame_index"])
            S = np.stack(df["observation.state"].to_numpy())[:, :7].astype(np.float64)
            ep = int(df["episode_index"].iloc[0])
            out.append((ds, ep, df["frame_index"].to_numpy().astype(int), S))
    return out


def make_poses(data_root: Path, q_home_rad, limits_rad, n: int = 10, margin_deg: float = LIMIT_MARGIN_DEG,
               direct_max_deg: float = 25.0, say: Callable[[str], None] = print) -> dict:
    """从数据集里挑 n-1 个真走过的从臂姿态 (+ SAFE_HOME 作 pose0)。过滤: 限位留 margin / 局部平滑 (排除传感毛刺) /
    低速 (演示时近乎停留) / FK 高度 / 从 SAFE_HOME 出发的路径高度; 挑法: 加权关节空间最远点采样; 排序: 最近邻。"""
    lim = np.degrees(np.asarray(limits_rad, dtype=np.float64))
    home = np.degrees(np.asarray(q_home_rad, dtype=np.float64))
    cands = []
    for ds, ep, fr, S in _load_follower_frames(data_root):
        if len(S) < 10:
            continue
        d = np.abs(np.diff(S, axis=0))                  # (T-1,7) 帧间
        for t in range(5, len(S) - 5, 3):
            q = S[t]
            if not np.all((q >= lim[:, 0] + margin_deg) & (q <= lim[:, 1] - margin_deg)):
                continue
            if float(d[t - 5:t + 5].max()) > 4.0:        # 毛刺 / 太快
                continue
            if float(np.abs(S[t + 1] - S[t - 1]).max()) / 2.0 > 1.5:   # > 45 deg/s 不要
                continue
            qr = np.radians(q)
            if height_problems(qr, POSE_FLOOR_M) or path_problems(np.radians(home), qr):
                continue
            cands.append((ds, ep, int(fr[t]), q))
    if not cands:
        raise ConfigError(f"{data_root}: 没有满足条件的候选帧 (数据集是否存在?)")
    say(f"[make-poses] 候选帧 {len(cands)} 个")
    F = np.array([c[3] * FEATURE_W for c in cands])
    chosen: list[int] = []
    dmin = np.linalg.norm(F - home * FEATURE_W, axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(dmin))
        chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(F - F[i], axis=1))
    order, cur, left = [], home, list(chosen)        # 最近邻排序, 让相邻姿态尽量能直达
    while left:
        i = min(left, key=lambda k: max_joint_deg(cur, cands[k][3]))
        order.append(i)
        left.remove(i)
        cur = cands[i][3]
    poses = [{"name": "p00_safe_home", "q": [round(float(x), 4) for x in home],
              "source": {"file": "realstack/calib/safe_home.yaml"}}]
    for k, i in enumerate(order, start=1):
        ds, ep, fr, q = cands[i]
        pts = nero_fk_points(np.radians(q))
        poses.append({"name": f"p{k:02d}", "q": [round(float(x), 2) for x in q],
                      "source": {"dataset": f"nero_data/{ds}", "episode": ep, "frame": fr},
                      "flange_z_m": round(float(pts[IDX_FLANGE, 2]), 3)})
    return {"unit": "deg", "poses": poses}


def write_poses_yaml(path: Path, doc: dict, cmd: str) -> None:
    head = (
        "# gravity-check 姿态表 (deg, 7 关节; 夹爪不在此表: 全程不发夹爪指令, 保持当前开口)。\n"
        f"# 生成: {cmd}\n"
        "# 规则: pose0 = SAFE_HOME (在固件限位外, 只有逐关节 move_cpv 能到, 豁免限位检查); 其余全部是从臂在采集数据里\n"
        "#   真走过的帧 (source = 数据集/episode/frame), 在 calib/joint_limits_spec.yaml 内留 >= 3 deg,\n"
        f"#   SDK MDH 正运动学: 法兰 / 腕心 z >= {POSE_FLOOR_M} m (v8 抓取最低法兰 z 约 0.14 m), 肘 z >= {ELBOW_FLOOR_M} m;\n"
        f"#   行程 (关节直线 + 等角速度两种近似) 途中法兰 / 腕心 z >= {PATH_FLOOR_M} m。\n"
        "#   挑法: j2/j4/j6 (权 1) + j3/j5 (权 0.5) 加权关节空间最远点采样; 顺序 = 最近邻 (相邻 <= 25 deg 直达, 否则途经 SAFE_HOME)。\n"
        "# 改动后跑 pytest realstack/tests/test_gravity_check.py (校验限位 / 高度 / 路径)。\n"
    )
    path.write_text(head + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, default_flow_style=None),
                    encoding="utf-8")


# ---------------------------------------------------------------- CLI

def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="realstack gravity-check",
        description="重力模型上机验证: 从臂慢速走安全姿态, 静止采电机力矩, 与 URDF 重力模型对比")
    ap.add_argument("--profile", default=DEFAULT_PROFILE, help=f"profile (默认 {DEFAULT_PROFILE}; 不用主臂)")
    ap.add_argument("--set", dest="overrides", action="append", nargs="+", default=[], metavar="K=V",
                    help="点路径覆盖 profile (可重复)")
    ap.add_argument("--poses", type=Path, default=POSES_FILE, help="姿态文件 (默认 calib/gravity_check_poses.yaml)")
    ap.add_argument("--auto", action="store_true", help="不逐步确认 (默认每次移动前按 Enter)")
    ap.add_argument("--fake", action="store_true", help="假臂演练 (不连硬件, 力矩用 模型x1.1 或合成函数)")
    ap.add_argument("--out", type=Path, default=None, help="输出目录 (默认 <logging.root>/gravity_check/<时间戳>)")
    ap.add_argument("--speed", type=int, default=15, help="移动速度 speed_percent (默认 15, 结束恢复 profile 值)")
    ap.add_argument("--settle", type=float, default=2.0, help="到位后静置秒数 (默认 2.0)")
    ap.add_argument("--sample", type=float, default=2.0, help="采样时长秒 (默认 2.0)")
    ap.add_argument("--hz", type=float, default=50.0, help="采样频率 (默认 50)")
    ap.add_argument("--tol-deg", type=float, default=1.5, help="到位容差 deg (默认 1.5)")
    ap.add_argument("--move-timeout", type=float, default=60.0, help="每段移动超时秒 (默认 60)")
    ap.add_argument("--compare", type=Path, default=None, metavar="RUN_DIR", help="离线: 对已有 run 目录重算对比")
    ap.add_argument("--payload", type=Path, default=None, metavar="YAML",
                    help="用某次的 fitted_payload.yaml 代替默认夹爪 payload 作为对比模型 (换批姿态验证拟合用)")
    ap.add_argument("--fit-offsets", action="store_true",
                    help="payload 拟合时另加逐关节常数偏置 (静摩擦 / 力矩零漂)")
    ap.add_argument("--make-poses", action="store_true", help="从采集数据集重新生成姿态文件")
    ap.add_argument("--data-root", type=Path, default=None, help="--make-poses 的 nero_data 目录")
    ap.add_argument("--n", type=int, default=10, help="--make-poses 姿态数 (含 SAFE_HOME)")
    return ap


FAKE_TAU_S = 0.3  # --fake 假臂一阶滞后时间常数 (s)


def _fake_hw(q_home, model, clock):
    import realstack.hw.fake.arm as fk
    if model is not None:
        fn = lambda q: 1.1 * np.asarray(model.torque(q), dtype=np.float64)  # noqa: E731
    else:
        fn = lambda q: np.array([0.0, 12.0 * math.sin(q[1]), 1.0 * math.sin(q[2]),  # noqa: E731
                                 5.0 * math.sin(q[1] + q[3]), 0.3 * math.sin(q[4]), 1.0 * math.sin(q[5]), 0.0])
    arm = fk.FakeArm(q0=np.asarray(q_home) + np.radians(3.0), tau=FAKE_TAU_S, clock=clock, cpv_tracks=True, torque_fn=fn)
    return arm, fk.FakeGripper(width0=0.05, clock=clock)


class _DirectSession:
    """注入 / 假臂用: connect + release (无相机, 不占 CAN 表)。"""

    def __init__(self, arm, gripper):
        self.arm, self.gripper = arm, gripper

    def __enter__(self):
        self.arm.connect()
        return self

    def __exit__(self, *exc):
        self.arm.release()  # 不 disconnect
        return False


def _real_session(profile, clock):
    import realstack.hw.fake.arm  # noqa: F401
    import realstack.hw.nero  # noqa: F401
    from realstack.hw.base import arm_registry, gripper_registry
    from realstack.hw.session import HardwareSession, arm_extra_kwargs
    hw = profile.hardware
    arm = arm_registry.create(hw.arm, clock=clock, cfg=hw, **arm_extra_kwargs(profile))
    try:
        gripper = gripper_registry.create(hw.arm, clock=clock, cfg=hw, arm=arm)
    except ConfigError:
        gripper = None
    # 不开相机; connect() = BRINGUP_INFER (含 check_bus_identity: 是从臂总线且无主臂帧)
    return HardwareSession(arm, gripper, {}, can_key=(hw.can_interface, hw.can_channel))


def gravity_check_main(argv: list[str], session_factory=None, ask: Callable[[str], str] = input,
                       clock: Clock | None = None, say: Callable[[str], None] = print) -> int:
    from realstack.config.calib import load_joint_limits, load_safe_home
    from realstack.config.loader import load_profile
    from realstack.config.schema import REPO_ROOT
    a = _parser().parse_args(argv)

    if a.compare is not None:
        if not (a.compare / "samples.npz").exists():
            say(f"[gravity] {a.compare} 下没有 samples.npz")
            return 2
        m, mn = load_model(a.payload)
        concl = compare_run(a.compare, m, mn, say=say, fit_offsets=a.fit_offsets)
        return 0 if "模型不可用" not in concl else 1

    profile = load_profile(a.profile, [kv for grp in a.overrides for kv in grp])
    q_home, _ = load_safe_home(profile.safe_home_file)
    limits = load_joint_limits(profile.safety.joint_limits_file)

    if a.make_poses:
        root = a.data_root or (REPO_ROOT / "nero_data")
        doc = make_poses(root, q_home, limits, n=a.n, say=say)
        write_poses_yaml(a.poses, doc, f"python -m realstack gravity-check --make-poses --n {a.n} (数据: {root.name}/)")
        say(f"[make-poses] 写入 {a.poses}")
        for p in doc["poses"]:
            say(f"  {p['name']:14s} {p['q']}  {p['source']}")
        return 0

    poses = load_poses(a.poses)
    probs = validate_poses(poses, q_home, limits, direct_max_deg=25.0)
    if probs:
        say("[gravity] 姿态文件未通过安全检查, 不运行:\n  " + "\n  ".join(probs))
        return 2
    poses[0] = PoseSpec(poses[0].name, np.asarray(q_home, dtype=np.float64).copy(), poses[0].source)  # 精确 SAFE_HOME
    cfg = CheckCfg(speed_percent=a.speed, settle_s=a.settle, sample_s=a.sample, sample_hz=a.hz, tol_deg=a.tol_deg,
                   move_timeout_s=a.move_timeout, auto=a.auto)
    model, note = load_model(a.payload)
    if model is None:
        say(f"[gravity] [提示] 重力模型不可用: {note}\n          照常采集落盘, 之后可 --compare <run_dir> 离线对比")
    clock = clock or MonotonicClock()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = a.out or (Path(profile.logging.root) / "gravity_check" / (stamp + ("_fake" if a.fake else "")))
    legs = plan_legs(poses, cfg.direct_max_deg)
    say(f"[gravity] profile={profile.name} 姿态 {len(poses)} 个 / 行程 {len(legs) + 1} 段 / 速度 {cfg.speed_percent}% / "
        f"{'自动' if cfg.auto else '逐步确认'}{' / 假臂演练' if a.fake else ''}; 输出 {out_dir}")
    say("[gravity] 夹爪不发指令 (保持当前开口); Ctrl+C 随时停 (停发运动, 臂原地保持)")

    if session_factory is not None:
        sess = session_factory(profile)
    elif a.fake:
        sess = _DirectSession(*_fake_hw(q_home, model, clock))
    else:
        sess = _real_session(profile, clock)
    recs: list[PoseRecord] = []
    res = RunResult("error", "未开始", recs)
    meta = {"profile": profile.name, "poses_file": str(a.poses), "fake": bool(a.fake), "stamp": stamp,
            "cfg": cfg.__dict__, "argv": list(argv), "model_note": note}
    try:
        with sess as s:
            res = run_check(s.arm, s.gripper, poses, cfg, clock, int(profile.hardware.speed_percent), ask=ask, say=say,
                            records=recs)
    except KeyboardInterrupt:  # 连接阶段 / 最后询问之外的 Ctrl+C
        res = RunResult("interrupted", "Ctrl+C (会话阶段)", recs)
    except HardwareError as e:
        say(f"[gravity] 硬件错误: {e}")
        res = RunResult("error", str(e), recs)
    except Exception as e:  # noqa: BLE001 — 意外异常: 已测姿态照样落盘
        import traceback
        traceback.print_exc()
        res = RunResult("error", repr(e), recs)
    if not res.records:
        say("[gravity] 没有任何姿态的测量, 不落盘")
        return 1
    save_samples(out_dir, res, meta)
    analyze(out_dir, [r.name for r in res.records], np.asarray([r.q_med for r in res.records]),
            np.asarray([r.tau_med for r in res.records]), np.asarray([r.approach_dir for r in res.records]),
            np.asarray([r.tau_std for r in res.records]), model, note, a.fit_offsets, say)
    say(f"[gravity] 落盘: {out_dir} (samples.npz / table.csv / summary.txt); 状态 {res.status}")
    return 0 if res.status == "ok" else 1


if __name__ == "__main__":
    sys.exit(gravity_check_main(sys.argv[1:]))
