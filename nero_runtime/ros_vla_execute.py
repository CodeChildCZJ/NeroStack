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

"""Single-block fallback using the same JTC execution session as the pipeline."""

from nero_runtime.ros_vla_session import VlaExecution


def execute_stationary_block(motion, actions, *, epoch, delay_max_s, tolerance_rad):
    """Single-block convenience wrapper over the same continuous execution session."""
    session = VlaExecution(
        motion, epoch, delay_max_s=delay_max_s, tolerance_rad=tolerance_rad
    )
    try:
        admitted = session.submit(actions, e_obs=0.0)
        if admitted["state"] != "ACCEPTED":
            raise RuntimeError("vla_initial_dispatch_late")
        session.finish()
        return session.result()
    except Exception as error:
        stopped = (
            session.abort()
            if session.mode
            or session.dispatch_attempted
            or session.admissions
            or motion._active
            or motion._pending
            else None
        )
        return {
            "ok": False,
            "state": "CANCELLED" if str(error).startswith("stopped_") else "FAILED",
            "reason": str(error),
            "stop": stopped,
            "outcome_unknown": motion._uncertain,
            "executed_actions": None,
            "accepted_goals": len(session.current_records),
        }
