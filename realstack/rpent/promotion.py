"""Auditable staged promotion gates for robot candidates."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
from typing import Mapping, Callable


class PromotionStage(IntEnum):
    SCHEMA = 1
    FAKE_REPLAY = 2
    OFFLINE_EVAL = 3
    SHADOW_INFERENCE = 4
    NO_MOTION_HARDWARE = 5
    BOUNDED_JOINT_TRIAL = 6
    OPERATOR_SUPERVISED_TASK = 7
    REPEATABILITY = 8
    BROADER_DEPLOYMENT = 9


@dataclass(frozen=True)
class GateEvidence:
    stage: PromotionStage
    candidate_id: str
    artifact_hashes: tuple[str, ...]
    metrics: Mapping[str, float]
    thresholds: Mapping[str, float]
    reviewer: str
    verified: bool
    blocking_limitations: tuple[str, ...] = ()

    def computed_pass(self) -> bool:
        return (
            self.verified
            and bool(self.candidate_id and self.artifact_hashes and self.reviewer)
            and not self.blocking_limitations
            and all(name in self.metrics and self.metrics[name] >= threshold for name, threshold in self.thresholds.items())
        )


@dataclass(frozen=True)
class PromotionReceipt:
    candidate_id: str
    allowed_stage: PromotionStage
    evidence_digest: str
    evaluator_id: str


@dataclass(frozen=True)
class PromotionDecision:
    candidate_id: str
    allowed_stage: PromotionStage | None
    passed: bool
    missing_stages: tuple[PromotionStage, ...]
    evidence: tuple[GateEvidence, ...]
    receipt: PromotionReceipt | None = None


def evaluate_promotion(
    candidate_id: str,
    requested: PromotionStage,
    evidence: tuple[GateEvidence, ...],
    *,
    evaluator_id: str = "",
    reviewer_authorized: Callable[[str, PromotionStage], bool] = lambda reviewer, stage: False,
) -> PromotionDecision:
    by_stage = {item.stage: item for item in evidence if item.candidate_id == candidate_id}
    required = tuple(PromotionStage(value) for value in range(PromotionStage.SCHEMA, requested + 1))

    def stage_passed(stage: PromotionStage) -> bool:
        item = by_stage.get(stage)
        return bool(item and item.computed_pass() and reviewer_authorized(item.reviewer, stage))

    missing = tuple(stage for stage in required if not stage_passed(stage))
    allowed = None
    for stage in required:
        if not stage_passed(stage):
            break
        allowed = stage
    receipt = None
    if not missing and evaluator_id:
        normalized = [
            {
                "stage": int(item.stage), "candidate_id": item.candidate_id,
                "artifact_hashes": item.artifact_hashes, "metrics": dict(sorted(item.metrics.items())),
                "thresholds": dict(sorted(item.thresholds.items())), "reviewer": item.reviewer,
            }
            for item in sorted(evidence, key=lambda value: value.stage)
        ]
        digest = hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        receipt = PromotionReceipt(candidate_id, requested, digest, evaluator_id)
    return PromotionDecision(candidate_id, allowed, not missing, missing, evidence, receipt)
