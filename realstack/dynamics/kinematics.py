"""Hardware-free serial-chain FK, geometric Jacobian and bounded numerical IK.

Transforms map tip/tool coordinates into the named base frame. IK returns
kinematic feasibility only, never trajectory/collision or hardware approval.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
from typing import Callable
import xml.etree.ElementTree as ET

import numpy as np

from .gravity import _axis_angle_R, _rpy_to_R, default_urdf_path


def rigid_transform(value, *, name: str = "transform") -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7, rtol=0)
    ):
        raise ValueError(f"{name} must be a proper rigid transform")
    return matrix.copy()


def _vector(text: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    value = np.asarray(default if text is None else [float(x) for x in text.split()], dtype=float)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError("URDF vector must contain three finite values")
    return value


def _rotation_log_left_inverse(phi: np.ndarray) -> np.ndarray:
    """Map base-frame angular perturbations to d log(R), stable at zero/pi."""
    x, y, z = phi
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta2 = float(phi @ phi)
    if theta2 < 1e-8:
        coefficient = 1 / 12 + theta2 / 720 + theta2 * theta2 / 30240
    else:
        theta = math.sqrt(theta2)
        coefficient = (1 - 0.5 * theta / math.tan(0.5 * theta)) / theta2
    return np.eye(3) - 0.5 * skew + coefficient * (skew @ skew)


@dataclass(frozen=True)
class _Joint:
    name: str
    child: str
    transform: np.ndarray
    axis: np.ndarray | None


@dataclass(frozen=True)
class IKOptions:
    position_tolerance_m: float = 1e-5
    orientation_tolerance_rad: float = 1e-4
    max_evaluations: int = 1500
    timeout_s: float = 2.0

    def __post_init__(self):
        for name in ("position_tolerance_m", "orientation_tolerance_rad", "timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.max_evaluations, bool) or not isinstance(self.max_evaluations, int) or self.max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer")


@dataclass(frozen=True)
class IKResult:
    success: bool
    q_rad: np.ndarray | None
    position_error_m: float | None
    orientation_error_rad: float | None
    evaluations: int
    reason: str

    def __post_init__(self):
        if self.success != (self.q_rad is not None):
            raise ValueError("only successful IK results may contain a joint solution")
        if self.q_rad is not None:
            q = np.asarray(self.q_rad, dtype=float).copy()
            q.flags.writeable = False
            object.__setattr__(self, "q_rad", q)


class _StopIK(Exception):
    def __init__(self, reason: str):
        self.reason = reason


class SerialKinematics:
    """One explicit base-to-tip path, sharing gravity's URDF rotation math."""

    def __init__(self, joints: tuple[_Joint, ...], *, base_frame: str, tip_frame: str, model_sha256: str):
        self._joints = joints
        self.base_frame = base_frame
        self.tip_frame = tip_frame
        self.model_sha256 = model_sha256
        self.joint_names = tuple(joint.name for joint in joints if joint.axis is not None)
        if not self.joint_names:
            raise ValueError("kinematic chain has no actuated joints")

    @classmethod
    def from_urdf(cls, path, *, base_frame: str, tip_frame: str) -> SerialKinematics:
        raw = Path(path).read_bytes()
        root = ET.fromstring(raw)
        names = [link.get("name") for link in root.findall("link")]
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("URDF links must have unique nonempty names")
        if base_frame not in names or tip_frame not in names or base_frame == tip_frame:
            raise ValueError("base and tip must be distinct declared links")
        by_child = {}
        joint_names = set()
        for element in root.findall("joint"):
            name = element.get("name")
            parent, child = element.find("parent"), element.find("child")
            if not name or name in joint_names or parent is None or child is None:
                raise ValueError("invalid or duplicate URDF joint")
            parent_name, child_name = parent.get("link"), child.get("link")
            if parent_name not in names or child_name not in names or child_name in by_child:
                raise ValueError("invalid link reference or multiple parents in URDF")
            joint_names.add(name)
            by_child[child_name] = (parent_name, element)
        path_elements = []
        current, visited = tip_frame, set()
        while current != base_frame:
            if current in visited or current not in by_child:
                raise ValueError("base-to-tip path is disconnected or cyclic")
            visited.add(current)
            current, element = by_child[current]
            path_elements.append(element)
        joints = []
        for element in reversed(path_elements):
            kind = element.get("type")
            if kind not in ("fixed", "revolute") or element.find("mimic") is not None:
                raise ValueError("only independent fixed/revolute joints are supported")
            origin = element.find("origin")
            matrix = np.eye(4)
            matrix[:3, 3] = _vector(None if origin is None else origin.get("xyz"))
            matrix[:3, :3] = _rpy_to_R(_vector(None if origin is None else origin.get("rpy")))
            axis = None
            if kind == "revolute":
                axis_element = element.find("axis")
                axis = _vector(None if axis_element is None else axis_element.get("xyz"), (1, 0, 0))
                norm = np.linalg.norm(axis)
                if not np.isfinite(norm) or norm < 1e-12:
                    raise ValueError("joint axis must have nonzero finite length")
                axis = axis / norm
                axis.flags.writeable = False
            matrix.flags.writeable = False
            joints.append(_Joint(element.get("name"), element.find("child").get("link"), matrix, axis))
        return cls(tuple(joints), base_frame=base_frame, tip_frame=tip_frame, model_sha256=hashlib.sha256(raw).hexdigest())

    @property
    def dof(self) -> int:
        return len(self.joint_names)

    def _q(self, value) -> np.ndarray:
        q = np.asarray(value, dtype=float)
        if q.shape != (self.dof,) or not np.all(np.isfinite(q)):
            raise ValueError(f"joint positions must contain {self.dof} finite radians")
        return q.copy()

    def _forward(self, q):
        q = self._q(q)
        transform, index = np.eye(4), 0
        links, axes, origins = {self.base_frame: transform.copy()}, [], []
        for joint in self._joints:
            transform = transform @ joint.transform
            if joint.axis is not None:
                axes.append(transform[:3, :3] @ joint.axis)
                origins.append(transform[:3, 3].copy())
                motion = np.eye(4)
                motion[:3, :3] = _axis_angle_R(joint.axis, q[index])
                transform = transform @ motion
                index += 1
            links[joint.child] = transform.copy()
        return links, axes, origins

    def link_transforms(self, q_rad) -> dict[str, np.ndarray]:
        return self._forward(q_rad)[0]

    def fk(self, q_rad, *, tip_to_tool=None) -> np.ndarray:
        transform = self._forward(q_rad)[0][self.tip_frame]
        return transform if tip_to_tool is None else transform @ rigid_transform(tip_to_tool, name="tip_to_tool")

    def jacobian(self, q_rad, *, tip_to_tool=None) -> np.ndarray:
        """Base-frame [linear velocity; angular velocity] Jacobian, 6 x dof."""
        links, axes, origins = self._forward(q_rad)
        transform = links[self.tip_frame]
        if tip_to_tool is not None:
            transform = transform @ rigid_transform(tip_to_tool, name="tip_to_tool")
        position = transform[:3, 3]
        return np.stack([np.r_[np.cross(axis, position - origin), axis] for axis, origin in zip(axes, origins)], axis=1)

    def inverse(
        self,
        target,
        seed_rad,
        *,
        joint_limits_rad,
        tip_to_tool=None,
        options: IKOptions | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> IKResult:
        """One deterministic local solve within explicitly supplied profile limits.

        The deadline/cancel checks are cooperative between internal evaluations.
        No random restart, seed clipping or approximate failed action is returned.
        SciPy is imported lazily so FK and Jacobian remain NumPy-only.
        """
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        target = rigid_transform(target, name="target")
        seed = self._q(seed_rad)
        limits = np.asarray(joint_limits_rad, dtype=float)
        if limits.shape != (self.dof, 2) or not np.all(np.isfinite(limits)) or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError("joint_limits_rad must contain finite lower/upper pairs")
        limits = limits.copy()
        if np.any(seed < limits[:, 0]) or np.any(seed > limits[:, 1]):
            raise ValueError("IK seed is outside the explicit joint limits")
        tool = None if tip_to_tool is None else rigid_transform(tip_to_tool, name="tip_to_tool")
        options = options or IKOptions()
        deadline = time.monotonic() + options.timeout_s
        evaluations = 0
        best = None
        solution = None
        cached_q = cached_rotation_error = None

        def check_interrupt():
            if cancelled is not None and cancelled():
                raise _StopIK("CANCELLED")
            if time.monotonic() >= deadline:
                raise _StopIK("TIMEOUT")

        def residual(q):
            nonlocal evaluations, best, solution, cached_q, cached_rotation_error
            check_interrupt()
            if evaluations >= options.max_evaluations:
                raise _StopIK("EVALUATION_LIMIT")
            evaluations += 1
            current = self.fk(q, tip_to_tool=tool)
            delta_p = current[:3, 3] - target[:3, 3]
            delta_r = Rotation.from_matrix(current[:3, :3] @ target[:3, :3].T).as_rotvec()
            cached_q, cached_rotation_error = np.asarray(q).copy(), delta_r
            p_error, r_error = float(np.linalg.norm(delta_p)), float(np.linalg.norm(delta_r))
            scaled = np.r_[delta_p / options.position_tolerance_m, delta_r / options.orientation_tolerance_rad]
            cost = float(scaled @ scaled)
            if best is None or cost < best[0]:
                best = (cost, p_error, r_error)
            check_interrupt()
            if p_error <= options.position_tolerance_m and r_error <= options.orientation_tolerance_rad:
                if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                    raise _StopIK("JOINT_LIMITS")
                solution = (np.asarray(q).copy(), p_error, r_error)
                raise _StopIK("CONVERGED")
            return scaled

        def jacobian(q):
            check_interrupt()
            if cached_q is None or not np.array_equal(q, cached_q):
                residual(q)
            geometric = self.jacobian(q, tip_to_tool=tool)
            result = np.vstack((
                geometric[:3] / options.position_tolerance_m,
                _rotation_log_left_inverse(cached_rotation_error) @ geometric[3:] / options.orientation_tolerance_rad,
            ))
            check_interrupt()
            return result

        reason = "NO_CONVERGENCE"
        try:
            # Check the exact seed before SciPy moves boundary seeds inward.
            residual(seed)
            least_squares(
                residual, seed, jac=jacobian, bounds=(limits[:, 0], limits[:, 1]), method="trf",
                max_nfev=options.max_evaluations, ftol=1e-10, xtol=1e-10, gtol=1e-10,
            )
        except _StopIK as stop:
            reason = stop.reason
        if solution is not None:
            q, p_error, r_error = solution
            return IKResult(True, q, p_error, r_error, evaluations, "CONVERGED")
        return IKResult(False, None, None if best is None else best[1], None if best is None else best[2], evaluations, reason)


def load_nero_kinematics() -> SerialKinematics:
    """Nominal SDK flange = URDF link7; no adapter plate or TCP is inferred."""
    model = SerialKinematics.from_urdf(default_urdf_path(), base_frame="base_link", tip_frame="link7")
    if model.joint_names != tuple(f"joint{i}" for i in range(1, 8)):
        raise ValueError("NERO model must retain SDK joint1..joint7 order")
    return model
