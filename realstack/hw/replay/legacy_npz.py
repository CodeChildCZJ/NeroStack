"""旧 traj npz (08-13 格式) 加载 + 用它冒充臂/夹爪的回放驱动。

对标: LeRobot `replay` 脚本 (用录制的 action/state 驱动 Robot 接口) / ros2 bag play。
差异: 回放的是 *状态* (state_deg_mm) 而非指令; 帧号由 move_j 调用推进 (一拍一帧), 不看墙钟,
     使离线测试与录制逐 tick 对齐; 臂与夹爪共享一个帧计数 (夹爪由臂构造)。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from realstack.core.errors import ContractError
from realstack.core.types import ArmState
from realstack.core.units import DEG2RAD, MM2M
from realstack.hw.base import arm_registry, gripper_registry


@dataclass
class LegacyTraj:
    t: np.ndarray  # (T,) float64
    state_deg_mm: np.ndarray  # (T,8) float32
    raw_deg_mm: np.ndarray  # (T,8) float32
    safe_deg_mm: np.ndarray  # (T,8) float32
    j2_bias: np.ndarray | None = None
    j4_bias: np.ndarray | None = None
    j7_bias: np.ndarray | None = None
    force_grip: np.ndarray | None = None
    tag: str = ""

    def __len__(self) -> int:
        return len(self.t)


def load_legacy_traj(path) -> LegacyTraj:
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        d = {k: np.asarray(z[k]) for k in z.files}
    for k in ("t", "state", "raw", "safe"):
        if k not in d:
            raise ContractError(f"{p.name}: missing column '{k}'")
    n = len(d["t"])
    for k in ("state", "raw", "safe"):
        if d[k].shape != (n, 8):
            raise ContractError(f"{p.name}: '{k}' shape {d[k].shape}, expected ({n}, 8)")
    parts = p.stem.split("_", 3)  # traj_<date>_<time>_<tag>
    tag = parts[3] if len(parts) == 4 else p.stem
    return LegacyTraj(
        t=d["t"].astype(np.float64),
        state_deg_mm=d["state"].astype(np.float32),
        raw_deg_mm=d["raw"].astype(np.float32),
        safe_deg_mm=d["safe"].astype(np.float32),
        j2_bias=d.get("j2_bias"), j4_bias=d.get("j4_bias"), j7_bias=d.get("j7_bias"),
        force_grip=d.get("force_grip"), tag=tag,
    )


@arm_registry.register("replay")
class ReplayArm:
    def __init__(self, traj: LegacyTraj, cfg=None, **_):
        if len(traj) == 0:
            raise ContractError("empty LegacyTraj")
        self.traj = traj
        self.k = 0
        self.commands: list[tuple] = []
        self.connected = False

    @property
    def frame(self) -> int:
        return min(self.k, len(self.traj) - 1)

    def connect(self) -> None:
        self.connected = True

    def release(self) -> None:
        self.connected = False

    def read(self) -> ArmState:
        s = self.traj.state_deg_mm[self.frame]
        q = s[:7].astype(np.float64) * DEG2RAD
        return ArmState(q=q, gripper=float(s[7]) * MM2M, status={"replay": True, "frame": self.frame})

    def move_j(self, q) -> None:
        self.commands.append(("move_j", np.array(q, dtype=np.float64)))
        self.k += 1

    def move_js(self, q) -> None:
        self.commands.append(("move_js", np.array(q, dtype=np.float64)))

    def move_mit(self, joint, p, v, kp, kd, t_ff) -> None:
        self.commands.append(("move_mit", joint, p, v, kp, kd, t_ff))

    def move_cpv(self, joint, pos) -> None:
        self.commands.append(("move_cpv", joint, pos))

    def read_motor_torques(self) -> np.ndarray:
        return np.zeros(7)

    def clear_errors(self) -> None:
        self.commands.append(("clear_errors",))

    def set_speed_percent(self, p) -> None:
        self.commands.append(("set_speed_percent", p))


@gripper_registry.register("replay")
class ReplayGripper:
    def __init__(self, arm: ReplayArm, cfg=None, **_):
        self.arm = arm
        self.commands: list[tuple] = []

    def read(self) -> float:
        return float(self.arm.traj.state_deg_mm[self.arm.frame, 7]) * MM2M

    def write(self, width_m: float, force_n: float) -> None:
        self.commands.append(("write", float(width_m), float(force_n)))
