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

"""Small adapters for MoveIt's standard allowed-collision matrix messages."""

from copy import deepcopy


def matrix_signature(matrix):
    """Compare semantic entries even when MoveIt sorts message rows."""
    names = matrix.entry_names
    return (
        tuple(
            sorted(
                (a, b, bool(matrix.entry_values[i].enabled[j]))
                for i, a in enumerate(names)
                for j, b in enumerate(names)
            )
        ),
        tuple(sorted(zip(matrix.default_entry_names, matrix.default_entry_values))),
    )


def contact_matrix(matrix, target, touch_links):
    """Preserve existing entries and defaults; grant target contact only."""
    from moveit_msgs.msg import AllowedCollisionEntry

    if (
        not target
        or not touch_links
        or len(set(touch_links)) != len(touch_links)
        or target in touch_links
    ):
        raise ValueError("Target contact requires distinct explicit touch links")
    if any(
        not isinstance(link, str) or not link or link not in matrix.entry_names
        for link in touch_links
    ):
        raise ValueError("Touch links must be collision links in the robot ACM")
    result = deepcopy(matrix)
    old_names = list(matrix.entry_names)
    names = old_names + ([target] if target not in old_names else [])
    defaults = dict(zip(matrix.default_entry_names, matrix.default_entry_values))
    rows = []
    for a in names:
        row = []
        for b in names:
            if a in old_names and b in old_names:
                allowed = bool(
                    matrix.entry_values[old_names.index(a)].enabled[old_names.index(b)]
                )
            else:
                values = [defaults[x] for x in (a, b) if x in defaults]
                allowed = bool(values) and all(values)
            if (a == target and b in touch_links) or (b == target and a in touch_links):
                allowed = True
            row.append(allowed)
        rows.append(AllowedCollisionEntry(enabled=row))
    result.entry_names, result.entry_values = names, rows
    return result
