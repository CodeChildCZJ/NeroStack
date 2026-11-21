"""Offline NERO model checks against independent MDH and pose differences."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from realstack.config.calib import load_joint_limits
from realstack.dynamics.gravity import load_default_model
from realstack.dynamics.kinematics import (
    IKOptions, SerialKinematics, _rotation_log_left_inverse, load_nero_kinematics, rigid_transform,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def model():
    return load_nero_kinematics()


@pytest.fixture
def limits():
    return load_joint_limits(ROOT / "calib/joint_limits_spec.yaml")


def test_fk_matches_sdk_mdh_and_existing_gravity_model(model, limits):
    from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

    gravity = load_default_model(payload=None)
    generator = np.random.default_rng(916)
    poses = [np.zeros(7), limits[:, 0], limits[:, 1]]
    poses.extend(generator.uniform(limits[:, 0], limits[:, 1], size=(500, 7)))
    for q in poses:
        transform = model.fk(q)
        sdk = np.asarray(fk_from_mdh(get_mdh("nero"), list(q)))
        # The URDF stores rounded RPY values; SDK MDH uses exact pi/2.
        assert np.linalg.norm(transform[:3, 3] - sdk[:3]) < 1e-7
        delta = transform[:3, :3] @ Rotation.from_euler("xyz", sdk[3:]).as_matrix().T
        assert np.linalg.norm(Rotation.from_matrix(delta).as_rotvec()) < 5e-7
        assert np.allclose(transform, gravity.link_transforms(q)["link7"], atol=1e-12, rtol=0)
    assert model.joint_names == tuple(f"joint{i}" for i in range(1, 8))
    assert model.base_frame == "base_link" and model.tip_frame == "link7"
    assert len(model.model_sha256) == 64


@pytest.mark.parametrize("with_tool", [False, True])
def test_geometric_jacobian_matches_pose_finite_difference(model, with_tool):
    q = np.array([0.3, -0.7, 0.2, 1.1, -0.5, 0.1, 0.4])
    tool = np.eye(4) if with_tool else None
    if tool is not None:
        tool[:3, 3] = [0.03, -0.04, 0.12]
        tool[:3, :3] = Rotation.from_euler("xyz", [0.2, -0.4, 0.3]).as_matrix()
    jacobian = model.jacobian(q, tip_to_tool=tool)
    step = 1e-6
    for index in range(7):
        delta = np.eye(7)[index] * step
        before, after = model.fk(q - delta, tip_to_tool=tool), model.fk(q + delta, tip_to_tool=tool)
        dp = (after[:3, 3] - before[:3, 3]) / (2 * step)
        dr = Rotation.from_matrix(after[:3, :3] @ before[:3, :3].T).as_rotvec() / (2 * step)
        assert np.allclose(jacobian[:, index], np.r_[dp, dr], atol=1e-7, rtol=0)


@pytest.mark.parametrize("angle", [0.0, 1e-10, 1e-4, 1.2, np.pi - 1e-3])
def test_ik_analytic_so3_residual_derivative_matches_finite_difference(model, angle):
    q = np.array([0.3, -0.7, 0.2, 1.1, -0.5, 0.1, 0.4])
    tool = np.eye(4)
    tool[:3, 3] = [0.04, -0.02, 0.1]
    current = model.fk(q, tip_to_tool=tool)
    phi = np.array([1, -2, 3], dtype=float)
    phi *= angle / np.linalg.norm(phi)
    target_rotation = Rotation.from_rotvec(-phi).as_matrix() @ current[:3, :3]
    geometric = model.jacobian(q, tip_to_tool=tool)
    analytic = np.vstack([geometric[:3], _rotation_log_left_inverse(phi) @ geometric[3:]])

    def error(q):
        transform = model.fk(q, tip_to_tool=tool)
        rotation_error = Rotation.from_matrix(transform[:3, :3] @ target_rotation.T).as_rotvec()
        return np.r_[transform[:3, 3], rotation_error]

    for i in range(7):
        delta = np.eye(7)[i] * 1e-6
        numeric = (error(q + delta) - error(q - delta)) / 2e-6
        assert np.allclose(analytic[:, i], numeric, atol=1e-7, rtol=0)


@pytest.mark.parametrize("bad", [np.zeros(6), np.zeros((7, 1)), np.full(7, np.nan)])
def test_invalid_joint_vectors_fail_before_geometry(model, bad):
    with pytest.raises(ValueError, match="finite radians"):
        model.fk(bad)


@pytest.mark.parametrize("bad", [np.eye(3), np.full((4, 4), np.nan), np.diag([1, 1, -1, 1]), np.ones((4, 4))])
def test_invalid_transforms_are_rejected(bad):
    with pytest.raises(ValueError):
        rigid_transform(bad)


def test_fixed_joint_before_and_after_revolute_is_not_dropped(tmp_path):
    path = tmp_path / "chain.urdf"
    path.write_text('''<robot name="test"><link name="base"/><link name="a"/><link name="b"/><link name="tip"/>
      <joint name="mount" type="fixed"><parent link="base"/><child link="a"/><origin xyz="1 0 0"/></joint>
      <joint name="axis" type="revolute"><parent link="a"/><child link="b"/><axis xyz="0 0 2"/></joint>
      <joint name="tool" type="fixed"><parent link="b"/><child link="tip"/><origin xyz="2 0 0"/></joint></robot>''', encoding="utf-8")
    chain = SerialKinematics.from_urdf(path, base_frame="base", tip_frame="tip")
    assert chain.joint_names == ("axis",)
    assert np.allclose(chain.fk([np.pi / 2])[:3, 3], [1, 2, 0])
    assert np.allclose(chain.jacobian([np.pi / 2])[:, 0], [-2, 0, 0, 0, 0, 1], atol=1e-12)


@pytest.mark.parametrize("kind,axis,mimic", [("prismatic", "0 0 1", ""), ("revolute", "0 0 0", ""), ("revolute", "0 0 1", '<mimic joint="other"/>')])
def test_unsupported_or_invalid_chain_is_rejected(tmp_path, kind, axis, mimic):
    path = tmp_path / "bad.urdf"
    path.write_text(f'''<robot name="bad"><link name="base"/><link name="tip"/>
      <joint name="j" type="{kind}"><parent link="base"/><child link="tip"/><axis xyz="{axis}"/>{mimic}</joint></robot>''', encoding="utf-8")
    with pytest.raises(ValueError):
        SerialKinematics.from_urdf(path, base_frame="base", tip_frame="tip")


@pytest.mark.parametrize("base,tip", [("absent", "link7"), ("link7", "base_link"), ("link7", "link7")])
def test_invalid_or_reverse_chain_is_rejected(base, tip):
    with pytest.raises(ValueError):
        SerialKinematics.from_urdf(ROOT / "calib/nero_urdf/nero_description.urdf", base_frame=base, tip_frame=tip)


@pytest.mark.parametrize("with_tool", [False, True])
def test_ik_reaches_pose_with_explicit_profile_limits_and_seed(model, limits, with_tool):
    q = np.array([0.3, -0.7, 0.2, 1.1, -0.5, 0.1, 0.4])
    tool = np.eye(4) if with_tool else None
    if tool is not None:
        tool[:3, 3] = [0.03, 0.01, 0.1]
        tool[:3, :3] = Rotation.from_euler("z", 0.4).as_matrix()
    target = model.fk(q, tip_to_tool=tool)
    seed = q + np.array([0.03, -0.02, 0.025, -0.04, 0.03, 0.02, -0.03])
    result = model.inverse(target, seed, joint_limits_rad=limits, tip_to_tool=tool)
    repeat = model.inverse(target, seed, joint_limits_rad=limits, tip_to_tool=tool)
    assert result.success, result
    assert np.allclose(result.q_rad, repeat.q_rad, atol=1e-12, rtol=0)
    assert result.position_error_m <= 1e-5 and result.orientation_error_rad <= 1e-4
    assert np.all(result.q_rad >= limits[:, 0]) and np.all(result.q_rad <= limits[:, 1])
    assert result.q_rad.flags.writeable is False
    actual = model.fk(result.q_rad, tip_to_tool=tool)
    assert np.linalg.norm(actual[:3, 3] - target[:3, 3]) <= 1e-5
    assert np.linalg.norm(Rotation.from_matrix(actual[:3, :3] @ target[:3, :3].T).as_rotvec()) <= 1e-4


def test_unreachable_target_never_returns_an_approximate_action(model, limits):
    target = np.eye(4)
    target[:3, 3] = [20, -30, 40]
    result = model.inverse(target, np.zeros(7), joint_limits_rad=limits, options=IKOptions(max_evaluations=80))
    assert not result.success and result.q_rad is None
    assert result.evaluations <= 80
    assert result.position_error_m > 1


def test_pose_at_seed_converges_without_moving_to_another_ik_branch(model, limits):
    seed = np.zeros(7)
    result = model.inverse(model.fk(seed), seed, joint_limits_rad=limits)
    assert result.success and result.evaluations == 1
    assert np.allclose(result.q_rad, seed, atol=1e-12, rtol=0)


def test_exact_boundary_seed_is_not_shifted_by_optimizer(model, limits):
    seed = limits[:, 0].copy()
    result = model.inverse(model.fk(seed), seed, joint_limits_rad=limits)
    assert result.success and result.evaluations == 1
    assert np.array_equal(result.q_rad, seed)


def test_cancel_during_fk_does_not_return_a_solution(model, limits, monkeypatch):
    seed = np.zeros(7)
    target = model.fk(seed)
    fk = model.fk
    stopped = False

    def cancel_during_fk(*args, **kwargs):
        nonlocal stopped
        result = fk(*args, **kwargs)
        stopped = True
        return result

    monkeypatch.setattr(model, "fk", cancel_during_fk)
    result = model.inverse(target, seed, joint_limits_rad=limits, cancelled=lambda: stopped)
    assert result.reason == "CANCELLED" and result.q_rad is None


def test_elapsed_budget_discards_even_a_converged_evaluation(model, limits, monkeypatch):
    target = model.fk(np.zeros(7))
    ticks = iter([10.0, 10.0, 11.0])
    monkeypatch.setattr("realstack.dynamics.kinematics.time.monotonic", lambda: next(ticks))
    result = model.inverse(target, np.zeros(7), joint_limits_rad=limits, options=IKOptions(timeout_s=0.5))
    assert result.reason == "TIMEOUT" and result.q_rad is None


def test_pi_rotation_is_solved_without_euler_wrap(tmp_path):
    path = tmp_path / "turn.urdf"
    path.write_text('''<robot name="turn"><link name="base"/><link name="tip"/>
      <joint name="j" type="revolute"><parent link="base"/><child link="tip"/><axis xyz="0 0 1"/></joint></robot>''', encoding="utf-8")
    chain = SerialKinematics.from_urdf(path, base_frame="base", tip_frame="tip")
    result = chain.inverse(chain.fk([np.pi]), [3.0], joint_limits_rad=[[-4, 4]])
    assert result.success and result.orientation_error_rad <= 1e-4


def test_budget_counts_numerical_jacobian_calls_and_cancel_is_explicit(model, limits):
    target = model.fk(np.full(7, 0.2))
    result = model.inverse(target, np.zeros(7), joint_limits_rad=limits, options=IKOptions(max_evaluations=2))
    assert not result.success and result.reason == "EVALUATION_LIMIT" and result.evaluations == 2
    cancelled = model.inverse(target, np.zeros(7), joint_limits_rad=limits, cancelled=lambda: True)
    assert cancelled.reason == "CANCELLED" and cancelled.q_rad is None and cancelled.evaluations == 0


def test_ik_cannot_escape_supplied_tight_joint_limits(model):
    tight = np.tile([-0.001, 0.001], (7, 1))
    target = model.fk([0.3, -0.7, 0.2, 1.1, -0.5, 0.1, 0.4])
    result = model.inverse(target, np.zeros(7), joint_limits_rad=tight)
    assert not result.success and result.q_rad is None
    with pytest.raises(ValueError, match="seed"):
        model.inverse(target, np.full(7, 0.2), joint_limits_rad=tight)


@pytest.mark.parametrize("overrides", [{"max_evaluations": True}, {"max_evaluations": 0}, {"timeout_s": np.inf}, {"position_tolerance_m": 0}, {"orientation_tolerance_rad": np.nan}])
def test_invalid_solver_options_fail_closed(overrides):
    with pytest.raises(ValueError):
        IKOptions(**overrides)
