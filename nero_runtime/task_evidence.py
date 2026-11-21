# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate configured real tasks from distinct sensor observations."""

import numpy as np


class SensorTaskEvaluator:
    """Keep task definitions in deployment config and planner claims separate.

    ``in_region`` checks the target centroid against ``bounds`` in the base frame.
    With ``relative_to: <query>`` the x/y bounds are about that object's sensed
    centroid instead (z stays absolute), so a movable container needs no fixed
    region (#426); the tool layer supplies the offset point.
    """

    def __init__(self, config=None):
        self.config = config or {}
        self._seen = set()
        self._count = 0
        self.outcome = None
        self.last_evidence = None
        if self.config:
            if self.config.get("kind") not in {
                "holding",
                "in_region",
            } or not self.config.get("query"):
                raise ValueError(
                    "Task requires kind=holding/in_region and a target query"
                )
            count = self.config.get("required_observations", 2)
            if type(count) is not int or count < 1:
                raise ValueError("required_observations must be a positive integer")
            if self.config["kind"] == "in_region":
                bounds = np.asarray(self.config.get("bounds"), float)
                if (
                    bounds.shape != (2, 3)
                    or not np.isfinite(bounds).all()
                    or np.any(bounds[0] >= bounds[1])
                ):
                    raise ValueError(
                        "Task region requires finite [lower_xyz, upper_xyz]"
                    )
                relative = self.config.get("relative_to")
                if relative is not None and (
                    not isinstance(relative, str) or not relative.strip()
                ):
                    raise ValueError("relative_to must be a nonempty object query")

    def update(self, evidence):
        if not self.config or evidence.get("query") != self.config["query"]:
            return None
        if evidence.get("source") != "nero_sensor_tools" or not evidence.get(
            "snapshot_id"
        ):
            raise ValueError("Task evidence requires an identified sensor observation")
        snapshot = evidence["snapshot_id"]
        if snapshot in self._seen:
            return self.outcome
        self._seen.add(snapshot)
        self.last_evidence = dict(evidence)
        verdict = None
        if self.config["kind"] == "holding":
            verdict = evidence.get("holding")
        elif evidence.get("point_xyz") is not None:
            point = np.asarray(evidence["point_xyz"], float)
            bounds = np.asarray(self.config["bounds"])
            if point.shape == (3,) and np.isfinite(point).all():
                verdict = bool(
                    np.all(point >= bounds[0]) and np.all(point <= bounds[1])
                )
        self._count = self._count + 1 if verdict is True else 0
        if self._count >= self.config.get("required_observations", 2):
            self.outcome = "success"
        return self.outcome

    def status(self):
        return {
            "outcome": self.outcome,
            "source": "sensor_evaluator",
            "matching_observations": self._count,
            "evidence": self.last_evidence,
        }
