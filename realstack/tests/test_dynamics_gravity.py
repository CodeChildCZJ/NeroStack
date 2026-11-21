"""realstack.dynamics.gravity: 解析解 / 势能有限差分 / payload / 竖直 j1 轴 / 默认夹爪与官方 xacro 一致。"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from realstack.dynamics import DEFAULT_GRIPPER_PAYLOAD, GravityModel, Payload, default_urdf_path, load_default_model
from realstack.dynamics.gravity import _parse_urdf

G = 9.81
L1, l1, m1 = 0.30, 0.12, 1.5
l2, m2 = 0.10, 0.8

_PLANAR = f"""<?xml version="1.0"?>
<robot name="planar2">
  <link name="base"><inertial><origin xyz="0.3 0.2 0.1"/><mass value="5.0"/></inertial></link>
  <link name="a"><inertial><origin xyz="{l1} 0 0" rpy="0.3 0.2 0.1"/><mass value="{m1}"/></inertial></link>
  <link name="b"><inertial><origin xyz="{l2} 0 0"/><mass value="{m2}"/></inertial></link>
  <link name="tool"/>
  <joint name="j1" type="revolute"><parent link="base"/><child link="a"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/><axis xyz="0 1 0"/></joint>
  <joint name="j2" type="revolute"><parent link="a"/><child link="b"/>
    <origin xyz="{L1} 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/></joint>
  <joint name="tool_fixed" type="fixed"><parent link="b"/><child link="tool"/><origin xyz="0.05 0 0"/></joint>
</robot>
"""


def _planar_expected(q1, q2, mp=0.0, lp=0.0):
    """绕 +y 转 q: x 轴转向 -z (q>0 往下垂); 托举力矩 = ∂V/∂q。"""
    c1, c12 = np.cos(q1), np.cos(q1 + q2)
    t2 = -G * (m2 * l2 + mp * lp) * c12
    t1 = -G * (m1 * l1 + (m2 + mp) * L1) * c1 + t2
    return np.array([t1, t2])


@pytest.fixture
def planar(tmp_path):
    p = tmp_path / "planar2.urdf"
    p.write_text(_PLANAR, encoding="utf-8")
    return p


def _real_urdf():
    p = default_urdf_path()
    if not p.is_file():
        pytest.skip(f"NERO URDF 缺失: {p}")
    return p


def _rand_q(rng, n=7):
    lim = np.deg2rad([[-150, 150], [-99, 99], [-150, 150], [-57, 122], [-150, 150], [-41, 50], [-89, 89]])
    return rng.uniform(lim[:n, 0], lim[:n, 1])


# ---- (a) 2 连杆解析解 ----
def test_planar_two_link_exact(planar):
    m = GravityModel.from_urdf(planar)
    assert m.joint_names == ["j1", "j2"]
    rng = np.random.default_rng(0)
    for q in rng.uniform(-np.pi, np.pi, size=(20, 2)):
        np.testing.assert_allclose(m.torque(q), _planar_expected(*q), atol=1e-12)
    # 水平伸直: 重力往 +q (往下) 拉, 托举力矩为负
    assert np.all(m.torque([0.0, 0.0]) < 0)
    assert m.total_mass() == pytest.approx(5.0 + m1 + m2)


# ---- (c) payload ----
def test_planar_payload_adds_expected_torque(planar):
    mp, lp = 0.4, 0.15
    m0 = GravityModel.from_urdf(planar)
    mpay = GravityModel.from_urdf(planar, payload=Payload(mp, (lp, 0.0, 0.0)))
    for q in np.random.default_rng(1).uniform(-np.pi, np.pi, size=(10, 2)):
        np.testing.assert_allclose(mpay.torque(q), _planar_expected(*q, mp=mp, lp=lp), atol=1e-12)
        np.testing.assert_allclose(mpay.torque(q) - m0.torque(q), _planar_expected(*q, mp=mp, lp=lp)
                                   - _planar_expected(*q), atol=1e-12)
    # 挂在 fixed 子 link (tool 在 b 后 0.05) 上 = 挂在 b 上 lp+0.05
    mtool = GravityModel.from_urdf(planar, payload=Payload(mp, (lp, 0.0, 0.0), parent_link="tool"))
    np.testing.assert_allclose(mtool.torque([0.3, -0.7]), _planar_expected(0.3, -0.7, mp=mp, lp=lp + 0.05),
                               atol=1e-12)
    assert mpay.total_mass() == pytest.approx(m0.total_mass() + mp)
    with pytest.raises(ValueError):
        GravityModel.from_urdf(planar, payload=Payload(mp, (0, 0, 0), parent_link="nope"))


def test_planar_base_rpy_and_gravity(planar):
    q = [0.4, -1.1]
    up = GravityModel.from_urdf(planar).torque(q)
    flipped = GravityModel.from_urdf(planar, base_rpy=(np.pi, 0.0, 0.0)).torque(q)  # 倒装: 重力在基座系反向
    np.testing.assert_allclose(flipped, -up, atol=1e-12)
    np.testing.assert_allclose(GravityModel.from_urdf(planar, gravity=2 * G).torque(q), 2 * up, atol=1e-12)


def test_bad_q_shape(planar):
    with pytest.raises(ValueError):
        GravityModel.from_urdf(planar).torque([0.0, 0.0, 0.0])
    with pytest.raises(FileNotFoundError):
        GravityModel.from_urdf(planar.parent / "missing.urdf")


def test_unsupported_joint_type(tmp_path):
    p = tmp_path / "f.urdf"
    p.write_text(_PLANAR.replace('type="fixed"', 'type="floating"'), encoding="utf-8")
    with pytest.raises(ValueError):
        GravityModel.from_urdf(p)


# ---- 真 NERO URDF ----
def test_nero_structure_and_masses():
    m = GravityModel.from_urdf(_real_urdf())
    assert m.joint_names == [f"joint{i}" for i in range(1, 8)]
    lm = m.link_masses()
    assert lm["base_link"] == pytest.approx(1.06458435)
    assert 4.0 < m.total_mass() < 5.0  # 厂家规格 4.8 kg; URDF 4.58
    # URDF 限位 = SDK 出厂限位表 (零位/方向与 SDK 一致的旁证)
    root = ET.parse(str(_real_urdf())).getroot()
    lims = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
            for j in root.findall("joint") if j.get("type") == "revolute"}
    assert np.rad2deg(lims["joint2"]) == pytest.approx((-99.7, 99.7), abs=0.1)
    assert np.rad2deg(lims["joint4"]) == pytest.approx((-57.9, 122.6), abs=0.1)
    assert np.rad2deg(lims["joint7"]) == pytest.approx((-90.0, 90.0), abs=0.1)


@pytest.mark.parametrize("payload", [None, DEFAULT_GRIPPER_PAYLOAD])
def test_nero_torque_is_potential_gradient(payload):
    """(b) τ = ∂V/∂q, V = Σ m g z_com (中心差分, 只用 FK 位置, 与力矩叉乘路径独立)。"""
    m = GravityModel.from_urdf(_real_urdf(), payload=payload)

    def V(q):
        ms, P = m.com_positions(q)
        return G * float(ms @ P[:, 2])
    rng = np.random.default_rng(42)
    h = 1e-6
    for _ in range(25):
        q = _rand_q(rng)
        fd = np.array([(V(q + h * e) - V(q - h * e)) / (2 * h) for e in np.eye(7)])
        np.testing.assert_allclose(m.torque(q), fd, atol=1e-6)


def test_nero_payload_increment_matches_point_mass():
    mp = Payload(0.3, (0.05, 0.01, -0.02))
    a = GravityModel.from_urdf(_real_urdf())
    b = GravityModel.from_urdf(_real_urdf(), payload=mp)
    rng = np.random.default_rng(7)
    for _ in range(10):
        q = _rand_q(rng)
        T = a.link_transforms(q)["link7"]
        p = T[:3, :3] @ np.array(mp.com_xyz_m) + T[:3, 3]

        def Vp(qq):
            Tq = a.link_transforms(qq)["link7"]
            return G * mp.mass_kg * (Tq[:3, :3] @ np.array(mp.com_xyz_m) + Tq[:3, 3])[2]
        h = 1e-6
        fd = np.array([(Vp(q + h * e) - Vp(q - h * e)) / (2 * h) for e in np.eye(7)])
        np.testing.assert_allclose(b.torque(q) - a.torque(q), fd, atol=1e-6)
        assert np.isfinite(p).all()


def test_nero_j1_vertical_has_zero_gravity_torque():
    """(d) j1 轴竖直 -> 任意 q 重力对 j1 无力矩; 基座倾斜后不再为 0。"""
    m = load_default_model()
    _, jinfo = m._fk(np.zeros(7))
    np.testing.assert_allclose(jinfo["joint1"][0], [0, 0, 1], atol=1e-12)
    rng = np.random.default_rng(3)
    for _ in range(20):
        assert abs(m.torque(_rand_q(rng))[0]) < 1e-12
    tilted = GravityModel.from_urdf(_real_urdf(), payload=DEFAULT_GRIPPER_PAYLOAD, base_rpy=(0.3, 0.0, 0.0))
    assert abs(tilted.torque(np.deg2rad([0, -90, 0, 90, 0, 0, 0]))[0]) > 0.1


def test_nero_safe_home_sign_matches_measurement():
    """真机 SAFE_HOME 静止读数 j2=+6.8, j4=-2.7 N·m: 模型至少符号一致、量级同档 (数值对照见 gravity_offline_check)。"""
    import yaml
    pose = yaml.safe_load((Path(__file__).resolve().parents[1] / "calib" / "safe_home.yaml").read_text(
        encoding="utf-8"))["pose"]
    tau = load_default_model().torque(np.deg2rad(pose[:7]))
    assert 4.0 < tau[1] < 9.0
    assert -4.0 < tau[3] < -1.0
    assert np.all(np.abs(tau[[0, 2, 4, 5, 6]]) < 0.6)


def test_load_default_model_payload_options():
    bare = load_default_model(None)
    dflt = load_default_model()
    assert dflt.total_mass() == pytest.approx(bare.total_mass() + DEFAULT_GRIPPER_PAYLOAD.mass_kg)
    custom = load_default_model(Payload(1.0, (0.1, 0, 0)))
    assert custom.total_mass() == pytest.approx(bare.total_mass() + 1.0)
    with pytest.raises(ValueError):
        load_default_model("gripper")


def test_default_gripper_payload_matches_xacro(tmp_path):
    """DEFAULT_GRIPPER_PAYLOAD = 官方 flange + gripper xacro 各 link 质量合成到 link7 系 (指在 0 开度)。"""
    d = _real_urdf().parent
    root = ET.Element("robot")
    ET.SubElement(root, "link", name="link7")
    for f in ("nero_with_flange_description.xacro", "nero_with_gripper_description.xacro"):
        r = ET.parse(str(d / f)).getroot()
        for e in r.findall("link") + r.findall("joint"):
            root.append(e)
    p = tmp_path / "gripper_merge.urdf"
    ET.ElementTree(root).write(str(p))
    links, joints, rt = _parse_urdf(p)
    assert rt == "link7"
    T = {rt: (np.eye(3), np.zeros(3))}
    for j in joints:
        R, pp = T[j.parent]
        T[j.child] = (R @ j.R, pp + R @ j.xyz)
    M, S = 0.0, np.zeros(3)
    for n, (mass, com) in links.items():
        M += mass
        S += mass * (T[n][1] + T[n][0] @ com)
    assert DEFAULT_GRIPPER_PAYLOAD.mass_kg == pytest.approx(M, abs=1e-6)
    np.testing.assert_allclose(DEFAULT_GRIPPER_PAYLOAD.com_xyz_m, S / M, atol=1e-5)
    assert DEFAULT_GRIPPER_PAYLOAD.parent_link is None
