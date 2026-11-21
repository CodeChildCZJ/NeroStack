"""观测/动作契约 (Protocol) + 注册表。

对标: openpi Policy 的输入/输出 transforms (policies/*_policy.py 的 Inputs/Outputs) 的客户端镜像。
差异: 契约在客户端侧显式 encode(快照 -> obs dict) / decode(模型动作 -> JointTarget 列表); 请求未声明的 conditioning
     或动作维度/有限性违约抛 ContractError, 而不是静默忽略。
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from realstack.core.errors import ContractError
from realstack.core.registry import Registry
from realstack.core.types import JointTarget
from realstack.core.units import MM2M, RAD2DEG, deg2rad

CAM_HIGH = "high"  # profile hardware.cameras 名
CAM_WRIST = "wrist"

contract_registry = Registry("contract")


class ObsContract(Protocol):
    name: str
    supported_conditioning: frozenset
    action_dim: int

    def encode(self, snap, prompt: str, conditioning: dict) -> dict: ...

    def decode(self, actions: np.ndarray) -> list[JointTarget]: ...


def check_conditioning(contract, conditioning: dict) -> None:
    bad = set(conditioning) - set(contract.supported_conditioning)
    if bad:
        raise ContractError(f"contract '{contract.name}' does not support conditioning {sorted(bad)}")


def decode_deg_mm(actions: np.ndarray) -> list[JointTarget]:
    """模型空间 (前 8 列: 7 关节 deg + 夹爪 mm) -> JointTarget (rad, m)。"""
    a = np.asarray(actions)
    if a.ndim != 2 or a.shape[1] < 8:
        raise ContractError(f"decode: expected (N,D>=8), got {a.shape}")
    out = []
    for i in range(a.shape[0]):
        row = a[i, :8].astype(np.float64)
        if not np.all(np.isfinite(row)):
            raise ContractError(f"decode: non-finite action at row {i}")
        out.append(JointTarget(q=deg2rad(row[:7]), gripper=float(row[7] * MM2M)))
    return out


def encode_state8(snap) -> np.ndarray:
    """[rad2deg(q)..., gripper_mm] float32 (8,), 与旧 _read_arm_state 同一算式。"""
    arm = snap.arm.value
    return np.array([float(x) * RAD2DEG for x in arm.q] + [float(arm.gripper) * 1000.0], dtype=np.float32)
