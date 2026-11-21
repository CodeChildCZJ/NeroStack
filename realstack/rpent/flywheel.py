"""Traceable data-return records; raw robot observations remain authoritative."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Any


@dataclass(frozen=True)
class RolloutManifest:
    episode_id: str
    robot_id: str
    policy_revision: str
    code_revision: str
    capability_revision: int
    event_refs: tuple[str, ...]
    observation_artifact_refs: tuple[str, ...]
    proposed_action_refs: tuple[str, ...]
    filtered_action_refs: tuple[str, ...]
    executed_action_refs: tuple[str, ...]
    intervention_refs: tuple[str, ...]
    operator_label_ref: str | None
    metadata: Mapping[str, Any]

    def ready_for_training_export(self) -> bool:
        return bool(
            self.episode_id
            and self.policy_revision
            and self.code_revision
            and self.event_refs
            and self.observation_artifact_refs
            and self.executed_action_refs
            and self.operator_label_ref
        )
