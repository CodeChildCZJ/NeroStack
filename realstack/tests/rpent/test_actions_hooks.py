from pathlib import Path

import numpy as np
import pytest

from realstack.rpent.capabilities import CalibrationState, CapabilityResolver, CapabilityState, CapabilityStatus, HealthState, nero_capability_contracts
from realstack.rpent.contracts import AbsoluteJointChunk, NERO_GRIPPER_MAX_M
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.events import CandidateDecision, DecisionHookRunner
from realstack.rpent.policy_adapter import PolicyIntentAdapter
from realstack.rpent.promotion import GateEvidence, PromotionStage, evaluate_promotion
from realstack.rpent.toolkit import nero_toolkit


class Immediate:
    def __init__(self, value): self.value, self.cancelled = value, False
    def result(self, timeout_s): return self.value
    def cancel(self): self.cancelled = True


def _snapshot():
    resolver = CapabilityResolver(nero_capability_contracts())
    statuses = {
        item.capability_id: CapabilityStatus(item.capability_id, CapabilityState.AVAILABLE, calibration=CalibrationState.VALID if item.required_calibrations else CalibrationState.NOT_REQUIRED, health=HealthState.HEALTHY)
        for item in nero_capability_contracts()
    }
    return resolver.resolve(statuses, revision=1, captured_at_monotonic_s=1.0)


def test_action_contract_uses_rad_and_physical_gripper_m():
    chunk = AbsoluteJointChunk(np.zeros((2, 7)), np.array([0.0, NERO_GRIPPER_MAX_M]))
    assert chunk.positions_rad.shape == (2, 7)
    assert chunk.gripper_opening_m.tolist() == [0.0, NERO_GRIPPER_MAX_M]
    with pytest.raises(RPentError):
        AbsoluteJointChunk(np.zeros((1, 8)), np.zeros(1))
    with pytest.raises(RPentError):
        AbsoluteJointChunk(np.zeros((1, 7)), np.array([NERO_GRIPPER_MAX_M + 0.001]))


def test_vla_conversion_happens_once_at_adapter_boundary():
    adapter = PolicyIntentAdapter(lambda chunk, token: None, lambda reason: None)
    actions = np.zeros((10, 8))
    actions[:, 7] = np.linspace(0.0, 1.0, 10)
    chunk = adapter.from_model_actions(actions, action_id="vla")
    assert chunk.gripper_opening_m[-1] == pytest.approx(0.076)
    with pytest.raises(RPentError):
        adapter.from_model_actions(np.zeros((11, 8)), action_id="too-long")


def test_unavailable_tools_remain_visible_and_fail_preflight():
    snapshot = _snapshot()
    items = dict(snapshot.items)
    items["kinematics.fk"] = CapabilityStatus("kinematics.fk", CapabilityState.UNAVAILABLE, reason_code="MISSING_KINEMATIC_MODEL")
    snapshot = type(snapshot)(snapshot.revision, snapshot.captured_at_monotonic_s, items)
    toolkit = nero_toolkit()
    assert "kinematics.fk" in toolkit.specs
    with pytest.raises(RPentError) as raised:
        toolkit.preflight("kinematics.fk", snapshot)
    assert raised.value.code is ErrorCode.CAPABILITY_UNAVAILABLE


def test_hook_rewrite_is_schema_capability_and_safety_revalidated():
    calls = []
    runner = DecisionHookRunner(lambda decision: calls.append(("schema", decision.revision)), lambda decision: calls.append(("safety", decision.revision)), nero_toolkit())
    original = CandidateDecision("env.step", {"q": [0]}, ("control.joint_absolute",))
    rewritten = runner.run(original, lambda decision: Immediate(CandidateDecision(decision.tool_name, {"q": [1]}, decision.required_capabilities)), _snapshot(), timeout_s=1.0)
    assert rewritten is not None and rewritten.revision == 1
    assert calls == [("schema", 1), ("safety", 1)]


def test_promotion_requires_verified_candidate_bound_evidence_and_authorized_reviewer():
    evidence = tuple(
        GateEvidence(stage, "candidate", (f"sha256:{stage.value}",), {"score": 1.0}, {"score": 0.9}, "reviewer", True)
        for stage in PromotionStage
        if stage <= PromotionStage.OFFLINE_EVAL
    )
    decision = evaluate_promotion("candidate", PromotionStage.SHADOW_INFERENCE, evidence, evaluator_id="gate-service", reviewer_authorized=lambda reviewer, stage: True)
    assert decision.passed is False
    assert decision.allowed_stage is PromotionStage.OFFLINE_EVAL
    assert decision.missing_stages == (PromotionStage.SHADOW_INFERENCE,)
    forged = evidence + (GateEvidence(PromotionStage.SHADOW_INFERENCE, "other-candidate", ("sha256:x",), {"score": 1.0}, {"score": 0.9}, "reviewer", True),)
    assert evaluate_promotion("candidate", PromotionStage.SHADOW_INFERENCE, forged, reviewer_authorized=lambda reviewer, stage: True).passed is False


def test_rpent_package_has_no_direct_driver_imports():
    root = Path(__file__).resolve().parents[2] / "rpent"
    forbidden = ("realstack.hw.", "pyAgxArm", "move_j(", "move_gripper")
    offenders = []
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.name}: {token}")
    assert offenders == []


def test_nonlogical_resets_are_declared_operator_gated_in_toolkit():
    toolkit = nero_toolkit()
    assert toolkit.specs["env.logical_reset"].side_effect.value == "POLICY_INTENT"
    for name in ("env.home", "env.scene_reset", "env.recover"):
        assert toolkit.specs[name].side_effect.value == "OPERATOR_GATED"


def test_hook_cannot_drop_server_derived_capabilities():
    runner = DecisionHookRunner(lambda decision: None, lambda decision: None, nero_toolkit())
    original = CandidateDecision("control.cartesian", {"pose": []}, ("control.cartesian",))
    rewritten = runner.run(original, lambda decision: Immediate(CandidateDecision("control.cartesian", decision.payload, ())), _snapshot(), timeout_s=1.0)
    assert rewritten.required_capabilities == ("control.cartesian",)
