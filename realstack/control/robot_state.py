"""get_robot_state (§10 第 2 步; 接口规格 v1.1 §1 = G2)。

**只读**: 只用 ControlLoop.latest_snapshot() (D28, 控制环每拍的快照引用)、hub.q_history (加锁拷贝)、SafetyState /
Arbiter 的当前值, 以及注入的求解器做 fk。**不碰 SDK** (RPC 线程不读硬件, 规格 §0.1 单写者 / Codex 10)。

字段 (规格 §1 表; 全部如实, 不补值):
  q_rad / q_seq / q_t_capture / q_age_s / q_freshness / q_freshness_detail
    q_freshness ∈ fresh / stale / unproven:
      fresh    = 样本来自 proven 证据 (freshness "proven", 或 "held:no_new_frame" = 证据仍 proven 只是这拍没新帧)
                 且 q_age_s <= fresh_max_age_s;
      stale    = 来自 proven 证据但太旧, 或 "held:read_failed";
      unproven = 其余 (未证明 / 证据坏了的沿用 / 驱动不给证据 "unknown" / 门控关时没有 freshness)。
    q_freshness_detail = hub 原样的 status.freshness (门控关时 None)。
  q_history = perception/q_history.py 的区间 (dict 列表; 门控关时 None + q_history_state=UNAVAILABLE)。
  gripper_width_m / gripper_t_capture / gripper_freshness / gripper_force_n / gripper_mode
    宽度 = 快照里的夹爪读数; t_capture / freshness 来自夹爪自己的 RxEvidence (门控开时), force 只作诊断。
  flange_pose / flange_source / flange_state —— 求解器 fk(q, tcp=None) 的 pose7 (xyz + 四元数 xyzw);
    flange_source = {"kind": "solver_fk", "solver_id", "profile_hash"} (8f G10 的 cam2world 要这个)。
  tcp_pose / tcp_state —— fk(q, validated TcpHandle); 没有 handle 或 nominal 未显式放行 -> None + UNAVAILABLE。
  flange_pose_sdk_xyzrpy / model_state / health —— 需要在控制环线程新增 SDK 采样, 第 3 步和 G3 的 model_mismatch
    闸门一起做; 本步如实给 None / "UNCHECKED" / UNAVAILABLE(not_sampled), 不拿别的值冒充。
  safety = {mode, active_source}; versions = {pyAgxArm, firmware(未读=None), solver_id, profile_hash}。
fresh_max_age_s 为暂定值, 待上机。
"""
from __future__ import annotations

from typing import Any, Callable, Protocol

import numpy as np

from realstack.core.types import RxEvidence



class Solver(Protocol):
    """规格 §7 (Codex G5 NeroSolver 实现; realstack 不 import Loom)。这里只用到 fk。"""
    solver_id: str
    profile_hash: str

    def fk(self, q_rad, tcp) -> Any: ...


def unavailable(reason: str) -> dict:
    return {"state": "UNAVAILABLE", "reason": reason}


def classify_freshness(detail: Any, age_s: float, fresh_max_age_s: float) -> str:
    if detail in ("proven", "held:no_new_frame"):
        return "fresh" if age_s <= fresh_max_age_s else "stale"
    if detail == "held:read_failed":
        return "stale"
    return "unproven"


def _pose7(v) -> np.ndarray:
    p = np.asarray(v, dtype=np.float64)
    if p.shape != (7,) or not np.all(np.isfinite(p)):
        raise ValueError(f"求解器 fk 应返回有限的 pose7, 得到 shape {p.shape}")
    n = float(np.linalg.norm(p[3:]))
    if not abs(n - 1.0) <= 1e-6:
        raise ValueError(f"求解器 fk 的四元数未归一 (|q|={n:.9f})")
    return p


def _fk(solver, q, tcp) -> tuple[list[float] | None, str | None]:
    try:
        return [float(x) for x in _pose7(solver.fk(q, tcp))], None
    except Exception as e:  # 求解器出错 / 输出不合法: 如实报, 不近似
        return None, f"solver_error:{type(e).__name__}:{e}"


def build_robot_state(snapshot, *, now: float, q_history=None, safety_mode=None, active_source=None,
                      solver: Solver | None = None, tcp=None, allow_nominal_tcp: bool = False,
                      fresh_max_age_s: float = 0.1, sdk_version: str | None = None) -> dict:
    """纯函数: 由一份 SensorSnapshot 组装 get_robot_state 的返回 (便于测试; RobotStateReader 负责取各输入)。"""
    if snapshot is None:  # 控制环还没跑过一拍
        return {"ok": False, **unavailable("no_snapshot_yet")}
    arm = snapshot.arm
    st = arm.value
    status = st.status if isinstance(st.status, dict) else {}
    q = np.asarray(st.q, dtype=np.float64)
    age = float(now) - float(arm.t_capture)
    detail = status.get("freshness")
    out: dict[str, Any] = {
        "ok": True, "state": "OK", "t_state": float(now), "clock_domain": "realstack_monotonic",
        "q_rad": [float(x) for x in q], "q_seq": int(arm.seq), "q_t_capture": float(arm.t_capture),
        "q_age_s": age, "q_freshness": classify_freshness(detail, age, fresh_max_age_s),
        "q_freshness_detail": detail,
    }
    if q_history is None:
        out["q_history"], out["q_history_state"] = None, unavailable("rx_freshness_off")
    else:
        out["q_history"] = [iv.as_dict() for iv in q_history.intervals()]
        out["q_history_state"] = {"state": "OK"}
    grip = status.get("gripper") if isinstance(status.get("gripper"), dict) else {}
    gev = grip.get("rx")
    g_proven = isinstance(gev, RxEvidence) and gev.state == "proven"
    out.update({
        "gripper_width_m": None if st.gripper is None else float(st.gripper),
        "gripper_t_capture": gev.t_rx if g_proven else None,
        "gripper_freshness": ("proven" if g_proven else
                              (f"unproven:{gev.reason}" if isinstance(gev, RxEvidence) else "unproven")),
        "gripper_force_n": grip.get("force_n"), "gripper_mode": grip.get("mode"),
    })
    if solver is None:
        out.update(flange_pose=None, flange_source=None, flange_state=unavailable("solver_unavailable"),
                   tcp_pose=None, tcp_state=unavailable("solver_unavailable"))
    else:
        out["flange_source"] = {"kind": "solver_fk", "solver_id": str(solver.solver_id),
                                "profile_hash": str(solver.profile_hash)}
        fp, err = _fk(solver, q, None)
        out["flange_pose"], out["flange_state"] = fp, ({"state": "OK"} if err is None else unavailable(err))
        if tcp is None:
            out["tcp_pose"], out["tcp_state"] = None, unavailable("tcp_not_validated")
        elif bool(getattr(tcp, "nominal", True)) and not allow_nominal_tcp:  # 没有 nominal 属性按 nominal 处理
            out["tcp_pose"], out["tcp_state"] = None, unavailable("nominal_not_allowed")
        else:
            tp, err = _fk(solver, q, tcp)
            out["tcp_pose"], out["tcp_state"] = tp, ({"state": "OK"} if err is None else unavailable(err))
    out.update({
        "flange_pose_sdk_xyzrpy": None, "flange_sdk_freshness": None, "flange_fk_diff_m": None,
        "flange_fk_diff_rad": None, "model_state": "UNCHECKED", "model_state_reason": "flange_sdk_not_sampled",
        "health": unavailable("not_sampled"),
        "safety": {"mode": getattr(safety_mode, "name", safety_mode),
                   "active_source": getattr(active_source, "name", active_source)},
        "versions": {"pyAgxArm": sdk_version, "firmware": None,
                     "solver_id": None if solver is None else str(solver.solver_id),
                     "profile_hash": None if solver is None else str(solver.profile_hash)},
    })
    return out


class RobotStateReader:
    """绑定控制环的只读入口: get_robot_state() 可在任意线程调 (RPC 线程), 不碰硬件。"""

    def __init__(self, loop, *, solver: Solver | None = None, tcp=None, allow_nominal_tcp: bool = False,
                 fresh_max_age_s: float = 0.1, sdk_version: Callable[[], str | None] | None = None):
        if not (np.isfinite(fresh_max_age_s) and fresh_max_age_s > 0):
            raise ValueError(f"fresh_max_age_s 必须是有限正数, 得到 {fresh_max_age_s!r}")
        self.loop = loop
        self.clock = loop.clock
        self.solver = solver
        self.tcp = tcp
        self.allow_nominal_tcp = bool(allow_nominal_tcp)
        self.fresh_max_age_s = float(fresh_max_age_s)
        if sdk_version is None:
            from realstack.hw.nero.rx_monitor import installed_sdk_version
            sdk_version = installed_sdk_version
        self._sdk_version = sdk_version()  # 启动时读一次 (包版本运行中不变)

    def get_robot_state(self) -> dict:
        p = self.loop.parts
        return build_robot_state(
            self.loop.latest_snapshot(), now=self.clock.now(), q_history=getattr(p.hub, "q_history", None),
            safety_mode=p.safety_state.mode, active_source=getattr(p.arbiter, "active", None),
            solver=self.solver, tcp=self.tcp, allow_nominal_tcp=self.allow_nominal_tcp,
            fresh_max_age_s=self.fresh_max_age_s, sdk_version=self._sdk_version)
