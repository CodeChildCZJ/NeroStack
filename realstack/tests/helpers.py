"""测试辅助 (不进产品代码): deg/mm <-> JointTarget, 直读 traj npz。

对标: 无; 差异: 无。
"""
import numpy as np

from realstack.core.types import JointTarget
from realstack.core.units import DEG2RAD, M2MM, MM2M, RAD2DEG


def target_from_deg_mm(a) -> JointTarget:
    a = np.asarray(a, dtype=np.float64)
    return JointTarget(q=a[:7] * DEG2RAD, gripper=float(a[7] * MM2M))


def to_deg_mm(t: JointTarget) -> np.ndarray:
    return np.concatenate([np.asarray(t.q) * RAD2DEG, [t.gripper * M2MM]])


def load_npz_traj(path) -> dict:
    """字段 t,state,raw,safe,j2_bias,j4_bias,j7_bias,force_grip; 缺 bias -> 0, 缺 force_grip -> NaN。"""
    with np.load(path, allow_pickle=False) as z:
        d = {k: np.asarray(z[k]) for k in z.files}
    n = len(d["t"])
    for k in ("j2_bias", "j4_bias", "j7_bias"):
        d.setdefault(k, np.zeros(n))
    d.setdefault("force_grip", np.full(n, np.nan))
    return d
