"""几何量的显式有效性检查（纯 numpy；new-machine-8f；Codex OFFLINE-R2 对 45a777e 的评审 #1/#2/#4）。

每个函数返回 None（有效），或者返回一条人能读懂的原因。调用方据此报 UNAVAILABLE，不做任何修补或近似。
容差与 realstack/hw/cameras/rpent_views.py:_t_state 一致（旋转正交性与行列式 1e-4）。
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["SE3_ROT_TOL", "se3_problem", "pinhole_k_problem", "age_problem", "check_positive_finite"]

SE3_ROT_TOL = 1e-4


def se3_problem(M) -> str | None:
    """M 必须是真正的刚体变换：有限的 4x4、末行 [0, 0, 0, 1]、旋转正交且 det = +1（不允许缩放和镜像）。"""
    try:
        A = np.asarray(M, dtype=np.float64)
    except (TypeError, ValueError):
        return "not a finite 4x4"
    if A.shape != (4, 4) or not np.isfinite(A).all():
        return "not a finite 4x4"
    if not np.array_equal(A[3], [0.0, 0.0, 0.0, 1.0]):
        return f"not a proper SE(3) transform: last row {A[3].tolist()} != [0, 0, 0, 1]"
    R = A[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=SE3_ROT_TOL, rtol=0.0):
        return "not a proper SE(3) transform: rotation is not orthonormal"
    det = float(np.linalg.det(R))
    if abs(det - 1.0) > SE3_ROT_TOL:
        return f"not a proper SE(3) transform: rotation det {det:.6g} != +1"
    return None


def pinhole_k_problem(K) -> str | None:
    """K 必须是零斜切的针孔内参：有限的 3x3，fx > 0，fy > 0，K[0,1] = K[1,0] = K[2,0] = K[2,1] = 0，K[2,2] = 1。
    本仓库的反投影只支持这种形式，其他形式（负焦距、带斜切等）一律拒绝，不做"尽量支持"。"""
    try:
        A = np.asarray(K, dtype=np.float64)
    except (TypeError, ValueError):
        return "color intrinsics unavailable (not a finite 3x3)"
    if A.shape != (3, 3) or not np.isfinite(A).all():
        return "color intrinsics unavailable (not a finite 3x3)"
    if not (A[0, 0] > 0 and A[1, 1] > 0):
        return f"color K is not a valid pinhole K: focal lengths fx={A[0, 0]:g}, fy={A[1, 1]:g} must be > 0"
    if A[0, 1] != 0 or A[1, 0] != 0 or A[2, 0] != 0 or A[2, 1] != 0 or A[2, 2] != 1:
        return "color K is not a valid zero-skew pinhole K (expected [[fx,0,cx],[0,fy,cy],[0,0,1]])"
    return None


def age_problem(name: str, age_s, timeout_s: float) -> str | None:
    """单路数据流的年龄：必须是有限值，不能为负（采集时刻晚于"现在"说明时钟不一致），也不能超过 timeout_s。"""
    if age_s is None:
        return f"{name} capture age unavailable"
    a = float(age_s)
    if not math.isfinite(a):
        return f"{name} capture age unavailable (non-finite)"
    if a < 0:
        return f"{name} capture time is {-a:.3f} s after now (clock mismatch)"
    if a > timeout_s:
        return f"{name} age {a:.3f} s > {timeout_s:g} s"
    return None


def check_positive_finite(name: str, x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be a positive finite number, got {x!r}") from e
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return v
