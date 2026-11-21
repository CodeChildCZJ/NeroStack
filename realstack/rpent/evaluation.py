"""Operator/evaluator labels and intervention-aware episode outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .errors import ErrorCode, RPentError


class Outcome(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    TASK_FAILURE = "TASK_FAILURE"
    OBSERVATION_INVALID = "OBSERVATION_INVALID"
    SAFETY_REJECTED = "SAFETY_REJECTED"
    OPERATOR_INTERRUPTED = "OPERATOR_INTERRUPTED"
    HARDWARE_FAULT = "HARDWARE_FAULT"
    INFRASTRUCTURE_FAILURE = "INFRASTRUCTURE_FAILURE"


class LabelSource(str, Enum):
    OPERATOR = "OPERATOR"
    TASK_EVALUATOR = "TASK_EVALUATOR"
    SAFETY_EVENT = "SAFETY_EVENT"


@dataclass(frozen=True)
class EpisodeLabel:
    episode_id: str
    outcome: Outcome
    source: LabelSource
    author: str
    monotonic_timestamp_s: float
    scene_reset_id: str | None
    notes: str = ""
    metrics: Mapping[str, float] | None = None
    evidence_refs: tuple[str, ...] = ()

    def validate_for_real_robot(self) -> None:
        if not self.author:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "real-robot labels require an author")
        if self.source not in (LabelSource.OPERATOR, LabelSource.TASK_EVALUATOR, LabelSource.SAFETY_EVENT):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "unsupported real-robot label source")
        if self.outcome in (Outcome.SUCCESS, Outcome.PARTIAL_SUCCESS, Outcome.TASK_FAILURE) and not self.scene_reset_id:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "task outcome labels require a scene reset id")
