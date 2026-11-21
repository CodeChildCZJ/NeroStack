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

"""Single inference worker; only the owning thread may commit ROS goals."""

import math
import time
from concurrent.futures import ThreadPoolExecutor

from nero_runtime.contracts import validate_model_actions


def moving_inference_decision(session, latencies, *, e_obs=None):
    """Use measured latency and the committed clock, never predicted arm feedback."""
    config = session.motion.config
    decision = {"mode": config.vla_inference_mode, "allowed": False}
    if config.vla_inference_mode == "always":
        return decision | {"allowed": True, "reason": "unconditional_baseline"}
    if config.vla_inference_mode == "synchronous":
        return decision | {"reason": "synchronous_baseline"}
    # The first request can include JIT. Bootstrap the estimate while stationary.
    recent = latencies[1:][-config.vla_latency_window :]
    if not recent:
        return decision | {"reason": "latency_bootstrap"}
    estimate = max(recent)
    now = session.now_ns()
    remaining = max(0.0, (session.current.arm.end_ns - now) / 1e9)
    lead, allowance = session.lead_s(), session.timing_allowance_s()
    needed = estimate + allowance + lead
    observed = session.current.progress(now) if e_obs is None else e_obs
    future_progress = session.current.progress(now + round(needed * 1e9))
    rows_survive = future_progress - observed < config.vla_use_length / 30 - 1e-12
    allowed = needed < remaining and rows_survive
    return decision | {
        "allowed": allowed,
        "reason": "window_available" if allowed else "insufficient_committed_window",
        "latency_estimate_s": estimate,
        "latency_samples": len(recent),
        "remaining_s": remaining,
        "lead_s": lead,
        "planning_dispatch_allowance_s": allowance,
        "predicted_execution_advance_s": future_progress - observed,
    }


def run_policy_pipeline(env, session, *, task_text, policy_ref, action_budget):
    generation = env._stop_generation
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nero-vla-inference")
    pending = context = None
    last_capture = None
    latencies, capture_fallbacks = [], []
    decisions = []
    admission_deadline = None
    use_length = session.motion.config.vla_use_length
    budget_s = action_budget / 30

    def infer(observation):
        started = time.monotonic()
        prediction = env._policy(observation, task_text, policy_ref)
        return prediction, time.monotonic() - started

    def idle_observation():
        env._motion_done_at = session.settled_at
        if env._motion_done_at is None:
            config = session.motion.config
            env._motion_done_at = (
                time.monotonic()
                - config.stationary_window_s
                - 0.1
                - (session.delay or 0)
                - config.stationary_extra_delay_s
            )
            env._needs_settle = True
        else:
            env._needs_settle = False
        observation, _ = env.observe()
        observation = dict(observation)
        if "policy_frames" in observation:
            observation["frames"] = observation["policy_frames"]
        observation["vla_execution"] = session.frozen_prefix(time.monotonic())
        return observation, session.progress_s

    try:
        while True:
            if env._stop_generation != generation:
                raise RuntimeError("stopped_during_inference")
            if (
                admission_deadline is not None
                and time.monotonic() >= admission_deadline
            ):
                raise TimeoutError("vla_acceptance_admission_timeout")
            session.poll()
            if pending is None:
                if (budget_s - session.progress_s) * 30 < 1 - 1e-9:
                    session.finish()
                    break
                if (
                    session.current is not None
                    and (budget_s - session.current.reference.e_end) * 30 < 1 - 1e-9
                ):
                    session.finish()
                    break
                if session.current is not None and session.goals_done():
                    session.finish()
                observation_started = time.monotonic()
                if session.current is None:
                    observation, e_obs = idle_observation()
                else:
                    decision = moving_inference_decision(session, latencies)
                    decisions.append(decision)
                    if not decision["allowed"]:
                        session.finish()
                        continue
                    try:
                        observation = env.cameras.policy_snapshot(
                            timeout_s=0.5,
                            not_before_monotonic_s=max(
                                last_capture or 0.0, session.anchor_ns / 1e9
                            ),
                        )
                        last_capture = observation["latest_capture_monotonic_s"]
                        capture = observation["capture_monotonic_s"]
                        e_obs = session.capture_progress(capture)
                        if session.motion.config.vla_inference_mode == "latency":
                            after_capture = moving_inference_decision(
                                session, latencies, e_obs=e_obs
                            )
                            if not after_capture["allowed"]:
                                decisions.append(
                                    after_capture | {"after_capture": True}
                                )
                                session.finish()
                                continue
                        observation["vla_execution"] = session.frozen_prefix(capture)
                    except (RuntimeError, AttributeError) as error:
                        capture_fallbacks.append(str(error))
                        session.finish()
                        continue
                context = {
                    "e_obs": e_obs,
                    "snapshot_id": observation.get("snapshot_id"),
                    "observation_s": time.monotonic() - observation_started,
                }
                pending = worker.submit(infer, observation)
            if pending.done():
                prediction, latency = pending.result()
                if env._stop_generation != generation:
                    raise RuntimeError("stopped_during_inference")
                latencies.append(latency)
                rows = validate_model_actions(prediction)[:use_length]
                available = max(
                    0, math.floor((budget_s - context["e_obs"]) * 30 + 1e-9)
                )
                rows = rows[:available]
                if not len(rows):
                    session.finish()
                    break
                def submit():
                    timings = getattr(session, "chunk_timings", [])
                    previous = len(timings)
                    try:
                        return session.submit(rows, e_obs=context["e_obs"])
                    finally:
                        for timing in timings[previous:]:
                            timing.update(
                                observation_s=context["observation_s"],
                                inference_s=latency,
                            )

                result = submit()
                if result["state"] == "ACCEPTED":
                    admission_deadline = None
                    env._motion_epoch += 1
                    env._needs_settle = True
                elif result["state"] in {"EXPIRED", "LATE"}:
                    session.finish()
                    if result.get("reason") == "acceptance_window_insufficient":
                        if admission_deadline is None:
                            admission_deadline = (
                                time.monotonic() + session.motion.config.timeout_s
                            )
                    if (
                        result["state"] == "LATE"
                        and result.get("reason") != "acceptance_window_insufficient"
                    ):
                        restarted = submit()
                        if restarted["state"] == "ACCEPTED":
                            env._motion_epoch += 1
                            env._needs_settle = True
                pending = context = None
            elif session.current is not None and session.goals_done():
                # Execution progress freezes while a slow inference finishes.
                session.finish()
            time.sleep(0.005)
        result = session.result()
        env._steps += result["executed_actions"]
        env._motion_done_at = result["settled_monotonic_s"]
        env._needs_settle = False
        result.update(
            inference_latency_s=latencies,
            moving_capture_fallbacks=capture_fallbacks,
            inference_schedule_decisions=decisions,
            execution_use_length=use_length,
        )
        return result
    except Exception as error:
        mutated = bool(
            session.admissions
            or env.motion._active
            or env.motion._pending
            or session.mode
            or session.dispatch_attempted
        )
        stopped = session.abort() if mutated else None
        env._motion_done_at, env._needs_settle = time.monotonic(), mutated
        if mutated:
            env._steps_known = False
        return {
            "ok": False,
            "state": "CANCELLED" if str(error).startswith("stopped_") else "FAILED",
            "reason": str(error),
            "stop": stopped,
            "outcome_unknown": env.motion._uncertain,
            "executed_actions": None if mutated else 0,
            "admissions": session.admissions,
            "inference_latency_s": latencies,
            "moving_capture_fallbacks": capture_fallbacks,
            "inference_schedule_decisions": decisions,
            "execution_use_length": use_length,
            "acceptance_timing": getattr(session, "acceptance_timing", lambda: {})(),
            "chunk_timings": getattr(session, "chunk_timings", []),
            "endpoint_diagnostics": getattr(session, "endpoint_diagnostics", []),
        }
    finally:
        if pending is not None:
            pending.cancel()
        worker.shutdown(wait=False, cancel_futures=True)
