"""NERO 静态重力矩模型 (离线, 纯 numpy): τ_g(q) = Σ_i J_com,i(q)^T · m_i · g, 供日后 MIT 模式重力补偿前馈用。

对标: Pinocchio computeGeneralizedGravity / rnea(q, 0, 0); 官方 agilex-arm-gravity-compensation nero/main_gc.py
      (Pinocchio inverse_dynamics(q, v, 0) 输出直接当 move_mit 的 t_ff 发)。
差异: 只算静力项 (v=0, a=0, 不含科氏/惯性项; 官方脚本把电机反馈速度也喂进去了, 但驱动里 velocity 被
      置 0, 实际也只剩重力项); 自带极简 URDF 解析器 (只读 inertial 质量/质心 + revolute/fixed 关节,
      prismatic 按 0 位当 fixed), 不依赖 pinocchio/mujoco; 夹爪当一个集中质量 Payload 挂末端。

约定 (2026-11-10 核对):
- 关节顺序 = URDF 从 base 往末端的 revolute 顺序 = SDK j1..j7; 角度直接用 SDK 读数 (rad), 零位/正方向与 SDK
  一致 —— 依据: 官方 main_gc.py 把 robot.get_joint_angles().msg 原样喂 pinocchio, 且 URDF limit 与 SDK
  出厂限位表对得上 (j2 ±1.74 rad = ±99.7°, j4 -1.01~2.14 = -57.9~122.6°, j7 ±90°)。
- 符号 = 电机为了**托住**臂必须**施加**的力矩 (holding torque) = ∂V/∂q, V = Σ m_i g z_i。
  即 Pinocchio g(q) 的符号; 静止时 τ_motor = g(q), 所以与 pyAgxArm get_motor_states(i).msg.torque
  (关节侧力矩, 由电流折算) 同号 —— 官方脚本正是把这个值原样当 t_ff 发出去补偿重力。
- 基座姿态 base_rpy (URDF 固定轴 xyz, rad): 世界重力 (0,0,-g) 转到基座系 g_b = R_wb^T g_w (同 core/agx_pinocchio.py)。

URDF 来源: realstack/calib/nero_urdf/ (agilexrobotics/agx_arm_urdf, MIT, 见该目录 README.md)。
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

_ACTUATED = ("revolute", "continuous")
_AS_FIXED = ("fixed", "prismatic")  # prismatic (夹爪手指) 按 0 位冻结


@dataclass(frozen=True)
class Payload:
    """末端集中质量。com_xyz_m 在 parent_link 坐标系下 (默认 = 链上最后一个 revolute 关节的子 link, NERO 即 link7)。"""
    mass_kg: float
    com_xyz_m: tuple[float, float, float]  # in the last arm link (flange) frame
    parent_link: str | None = None          # None = last link of the chain


# AgileX 夹爪 + 法兰转接盘, 折算到 link7 坐标系的集中质量。来源: agilexrobotics/agx_arm_urdf@680fa92
# nero_with_flange_description.xacro (flange_link 0.0477 kg) + nero_with_gripper_description.xacro
# (gripper_base 0.45 kg + 两指各 0.025 kg, 指在 0 开度)。合计 0.548 kg (厂家规格夹爪 500 g + 法兰 ~48 g)。
# 夹爪轴线 = link7 +x (flange_joint rpy(-90°,0,-90°)), 合成质心沿夹爪轴离 link7 原点 ~7.0 cm。
# 复现/校验: tests/test_dynamics_gravity.py::test_default_gripper_payload_matches_xacro。
DEFAULT_GRIPPER_PAYLOAD = Payload(mass_kg=0.54771096, com_xyz_m=(0.07012, 0.00013, -0.02354))


def _vec(s: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
    if s is None:
        return np.array(default, dtype=float)
    v = np.array([float(x) for x in s.split()], dtype=float)
    if v.shape != (3,):
        raise ValueError(f"URDF 三元组格式错误: {s!r}")
    return v


def _rpy_to_R(rpy) -> np.ndarray:
    """URDF rpy (固定轴 x→y→z) -> R = Rz(y) Ry(p) Rx(r)。"""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _axis_angle_R(axis: np.ndarray, th: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


@dataclass(frozen=True)
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    xyz: np.ndarray
    R: np.ndarray
    axis: np.ndarray


def _parse_urdf(path) -> tuple[dict, list[_Joint], str]:
    """-> (links {name: (mass, com_xyz)}, joints (按 base→末端 DFS 顺序), root_link)。忽略 xacro:* 等命名空间元素。"""
    root = ET.parse(str(path)).getroot()
    links: dict[str, tuple[float, np.ndarray]] = {}
    for ln in root.findall("link"):
        mass, com = 0.0, np.zeros(3)
        inertial = ln.find("inertial")
        if inertial is not None:
            m = inertial.find("mass")
            if m is not None:
                mass = float(m.get("value"))
            o = inertial.find("origin")
            if o is not None:
                com = _vec(o.get("xyz"))  # 惯量主轴朝向 (rpy) 对重力无关
        links[ln.get("name")] = (mass, com)
    joints = []
    for j in root.findall("joint"):
        jt = j.get("type")
        if jt not in _ACTUATED + _AS_FIXED:
            raise ValueError(f"不支持的关节类型 {jt!r} ({j.get('name')})")
        o = j.find("origin")
        a = j.find("axis")
        joints.append(_Joint(
            name=j.get("name"), type=jt, parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            xyz=_vec(o.get("xyz") if o is not None else None),
            R=_rpy_to_R(_vec(o.get("rpy") if o is not None else None)),
            axis=_vec(a.get("xyz") if a is not None else None, default=(1.0, 0.0, 0.0)),
        ))
    children = {j.child for j in joints}
    roots = [n for n in links if n not in children]
    if len(roots) != 1:
        raise ValueError(f"URDF 需恰好一个根 link, 得到 {roots}")
    by_parent: dict[str, list[_Joint]] = {}
    for j in joints:
        by_parent.setdefault(j.parent, []).append(j)
    ordered: list[_Joint] = []
    stack = [roots[0]]
    while stack:  # DFS: 保证父关节总在子关节之前
        cur = stack.pop()
        for j in reversed(by_parent.get(cur, [])):
            ordered.append(j)
            stack.append(j.child)
    return links, ordered, roots[0]


class GravityModel:
    """静态重力矩模型。构造用 from_urdf / load_default_model。"""

    def __init__(self, links: dict, joints: list[_Joint], root: str, payload: Payload | None,
                 base_rpy=(0.0, 0.0, 0.0), gravity: float = 9.81):
        self._links = dict(links)
        self._joints = list(joints)
        self._root = root
        act = [j for j in joints if j.type in _ACTUATED]
        if not act:
            raise ValueError("URDF 里没有 revolute 关节")
        # 要求 revolute 关节在同一条链上 (后一个是前一个的后代)
        parent_of = {j.child: j for j in joints}

        def ancestors(link):
            out = set()
            while link in parent_of:
                j = parent_of[link]
                out.add(j.name)
                link = j.parent
            return out
        for a, b in zip(act, act[1:]):
            if a.name not in ancestors(b.child):
                raise ValueError(f"revolute 关节不在单链上: {a.name} 不是 {b.name} 的祖先")
        self.joint_names: list[str] = [j.name for j in act]
        self._last_link = act[-1].child

        # 质量体: (挂靠 link, 质量, 局部质心)
        bodies = [(name, m, com) for name, (m, com) in self._links.items() if m > 0.0]
        self.payload = payload
        if payload is not None and payload.mass_kg != 0.0:
            pl = payload.parent_link or self._last_link
            if pl not in self._links:
                raise ValueError(f"payload.parent_link {pl!r} 不在 URDF 里")
            bodies.append((pl, float(payload.mass_kg), np.asarray(payload.com_xyz_m, dtype=float)))
        self._bodies = bodies
        # 每个 revolute 关节的子树 (link 集合)
        self._subtree: dict[str, set] = {}
        for j in act:
            self._subtree[j.name] = {lk for lk in self._links if j.name in ancestors(lk)}
        self._body_mask = np.array([[b[0] in self._subtree[jn] for b in bodies] for jn in self.joint_names],
                                   dtype=float)  # (n_joint, n_body)
        self._masses = np.array([b[1] for b in bodies], dtype=float)
        self.base_rpy = tuple(float(x) for x in base_rpy)
        self.gravity = float(gravity)
        self._g_base = _rpy_to_R(self.base_rpy).T @ np.array([0.0, 0.0, -self.gravity])

    @classmethod
    def from_urdf(cls, path, payload: Payload | None = None, base_rpy=(0.0, 0.0, 0.0),
                  gravity=9.81) -> "GravityModel":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"URDF 不存在: {path}")
        links, joints, root = _parse_urdf(path)
        return cls(links, joints, root, payload, base_rpy=base_rpy, gravity=gravity)

    # ---- 运动学 ----
    def _check_q(self, q_rad) -> np.ndarray:
        q = np.asarray(q_rad, dtype=float).reshape(-1)
        if q.shape != (len(self.joint_names),):
            raise ValueError(f"q 维度应为 ({len(self.joint_names)},), 得到 {q.shape}")
        return q

    def _fk(self, q: np.ndarray):
        """-> (links {name: (R, p)} 基座系, joints {revolute name: (axis_world, origin_world)})。"""
        qmap = dict(zip(self.joint_names, q))
        T = {self._root: (np.eye(3), np.zeros(3))}
        jinfo = {}
        for j in self._joints:
            Rp, pp = T[j.parent]
            Rj, pj = Rp @ j.R, pp + Rp @ j.xyz
            if j.type in _ACTUATED:
                jinfo[j.name] = (Rj @ (j.axis / np.linalg.norm(j.axis)), pj)
                Rj = Rj @ _axis_angle_R(j.axis, qmap[j.name])
            T[j.child] = (Rj, pj)
        return T, jinfo

    def link_transforms(self, q_rad, zero_offsets_rad=None) -> dict[str, np.ndarray]:
        """各 link 在基座系下的 4x4 位姿 (调试/可视化/标定用)。
        zero_offsets_rad: D57 关节零位 (真实角 = 读数 + δ, config.calib.load_joint_zero_offsets); None = 原始模型 (旧行为)。"""
        q = self._check_q(q_rad)
        if zero_offsets_rad is not None:
            q = q + self._check_q(zero_offsets_rad)
        T, _ = self._fk(q)
        out = {}
        for name, (R, p) in T.items():
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R, p
            out[name] = M
        return out

    def com_positions(self, q_rad) -> tuple[np.ndarray, np.ndarray]:
        """-> (masses (n,), 质心位置 (n,3) 基座系), 含 payload。"""
        T, _ = self._fk(self._check_q(q_rad))
        P = np.array([T[ln][1] + T[ln][0] @ com for ln, _, com in self._bodies])
        return self._masses.copy(), P

    # ---- 静力学 ----
    def torque(self, q_rad) -> np.ndarray:
        """(7,) N·m 托举力矩 (holding torque), SDK 关节顺序/符号; 静止时 ≈ pyAgxArm motor torque。"""
        q = self._check_q(q_rad)
        T, jinfo = self._fk(q)
        P = np.array([T[ln][1] + T[ln][0] @ com for ln, _, com in self._bodies])  # (n_body, 3)
        F = self._masses[:, None] * self._g_base[None, :]                          # 重力 (n_body, 3)
        tau = np.empty(len(self.joint_names))
        for k, jn in enumerate(self.joint_names):
            a, o = jinfo[jn]
            moment = np.cross(P - o, F) * self._body_mask[k][:, None]   # 重力对关节的力矩
            tau[k] = -a @ moment.sum(axis=0)                              # 电机须施加的 = 其反向
        return tau

    def total_mass(self) -> float:
        """URDF 全部 link 质量 (含固定的 base_link) + payload。"""
        return float(self._masses.sum())

    def link_masses(self) -> dict[str, float]:
        """URDF 各 link 质量 (不含 payload)。"""
        return {n: m for n, (m, _) in self._links.items()}


def default_urdf_path() -> Path:
    return Path(__file__).resolve().parents[1] / "calib" / "nero_urdf" / "nero_description.urdf"


_DEFAULT = "default"


def load_default_model(payload: Union[Payload, None, str] = _DEFAULT) -> GravityModel:
    """官方 NERO URDF + (默认) AgileX 夹爪 payload。payload=None 表示裸臂。"""
    if isinstance(payload, str):
        if payload != _DEFAULT:
            raise ValueError(f"payload 只接受 Payload / None / 'default', 得到 {payload!r}")
        payload = DEFAULT_GRIPPER_PAYLOAD
    return GravityModel.from_urdf(default_urdf_path(), payload=payload)
