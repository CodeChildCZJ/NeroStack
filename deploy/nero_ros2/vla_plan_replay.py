#!/usr/bin/env python3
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

"""Replay historical qpos8 chunks through the ROS adapter without ROS/devices."""

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np
import yaml
from nero_loom.command_gate import JOINTS, CommandGate
from realstack.control import online_ruckig as core

from nero_runtime.ros_vla_planner import VlaPlanner
from nero_runtime.ros_vla_stream import RosTimeMapping

CORE_SHA256 = "5df89af29f4a07707cf3814fe5c743b99f7d390a3d06a9d0f739dc939727fb81"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", required=True, type=Path)
    parser.add_argument("--limits", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunks-per-file", type=int, default=8)
    args = parser.parse_args()
    digest = hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest()
    if digest != CORE_SHA256:
        raise RuntimeError("shared core differs from the reviewed package B r3")
    bounds = np.radians(yaml.safe_load(args.limits.read_text())["limits"])
    limits = core.Limits.from_firmware([3.14] * 4 + [3.92] * 3, 30, 20, 800)
    planner = VlaPlanner(limits, bounds, core=core)
    configured = {
        name: {"lower": pair[0], "upper": pair[1]}
        for name, pair in zip(JOINTS[:7], bounds)
    }
    report = {
        "physical_robot_tested": False,
        "scope": "ROS planner and SDK-command gate only; no action transport",
        "core_sha256": digest,
        "execution_rows": 8,
        "inference_delays_ms": [100, 200, 300],
        "runs": [],
        "failures": [],
        "inputs_rejected": [],
    }
    started = time.monotonic()
    for path in sorted(args.trajectories.glob("*grip_works*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if max(abs(data["state"][:, 7])) < 2:
                continue
            for column in ("raw", "safe"):
                if column not in data or max(abs(data[column][:, 7])) < 2:
                    continue
                count = len(data[column]) // 8
                indices = np.unique(
                    np.linspace(0, count - 1, args.chunks_per_file, dtype=int)
                )
                for chunk in indices:
                    label = {"file": path.name, "column": column, "chunk": int(chunk)}
                    rows = data[column][chunk * 8 : (chunk + 1) * 8].astype(float)
                    rows[:, :7] = np.radians(rows[:, :7])
                    rows[:, 7] /= 76.0
                    measured = data["state"][chunk * 8].astype(float)
                    measured[:7] = np.radians(measured[:7])
                    measured[7] = np.clip(measured[7] / 1000.0, 0, 0.076)
                    try:
                        planner._rows(rows, measured)
                    except ValueError as error:
                        report["inputs_rejected"].append({
                            **label,
                            "reason": str(error),
                        })
                        continue
                    try:
                        plan = planner.first(
                            rows, measured, message_start_ns=0, switch_ns=50_000_000
                        )
                        now = [1.0]
                        gate = CommandGate(configured, clock=lambda: now[0])
                        gate.receive_feedback(JOINTS, measured, 1.0, 1.0)
                        if not gate.fresh():
                            raise AssertionError(
                                "historical start outside D47 feedback margin"
                            )
                        gate.enabled = True
                        assert gate.begin_vla(limits.v)
                        gate.observe_vla_goals(True)
                        raw_excess = 0.0
                        for t in range(
                            plan.arm.start_ns, plan.arm.end_ns + 1, 1_000_000
                        ):
                            q = np.asarray(plan.arm.sample(t).position)
                            lo, hi = (
                                np.minimum(bounds[:, 0], measured[:7]),
                                np.maximum(bounds[:, 1], measured[:7]),
                            )
                            raw_excess = max(
                                raw_excess, float(np.max(np.maximum(lo - q, q - hi)))
                            )
                            forwarded = gate.receive_command(
                                JOINTS, [*q, plan.gripper.sample(t)]
                            )
                            assert forwarded is not None, gate.reason
                            actual = np.array([forwarded[name] for name in JOINTS[:7]])
                            assert np.all(actual >= lo) and np.all(actual <= hi)
                        observed_ns = 60_000_000
                        replacements = []
                        for delay_ns in (100_000_000, 200_000_000, 300_000_000):
                            receive_ns = observed_ns + delay_ns
                            switch_ns = receive_ns + 50_000_000
                            measured_at_receive = [
                                *plan.arm.sample(
                                    min(receive_ns, plan.arm.end_ns)
                                ).position,
                                plan.gripper.sample(receive_ns),
                            ]
                            result = planner.replace(
                                plan,
                                rows,
                                measured_at_receive,
                                e_obs=plan.progress(observed_ns),
                                message_start_ns=receive_ns - 5_000_000,
                                switch_ns=switch_ns,
                            )
                            if result.plan is not None:
                                new = result.plan
                                clock = RosTimeMapping(0, 1_800_000_000_000_000_000)
                                new.check_dispatch(
                                    clock,
                                    monotonic_ns=receive_ns,
                                    ros_ns=clock.to_ros_ns(receive_ns),
                                    min_lead_ns=10_000_000,
                                    max_skew_ns=100_000,
                                )
                                for t in np.linspace(
                                    new.arm.start_ns, switch_ns, 41, dtype=int
                                ):
                                    assert new.arm.sample(int(t)).matches(
                                        plan.arm.sample(min(int(t), plan.arm.end_ns))
                                    )
                                    assert (
                                        abs(
                                            new.progress(int(t)) - plan.progress(int(t))
                                        )
                                        < 1e-12
                                    )
                            replacements.append({
                                "delay_ms": delay_ns // 1_000_000,
                                "expired": result.expired,
                                "dropped": result.dropped_rows,
                            })
                        report["runs"].append({
                            **label,
                            "rows_clipped": plan.rows_clipped,
                            "limit_clamped": plan.limit_clamped,
                            "gate_clamped": gate.gate_clamped,
                            "quantized_phase_cuts": plan.arm.quantized_phase_cuts,
                            "settle_snaps": plan.settle_snaps,
                            "jtc_curve_excess_rad": max(0.0, raw_excess),
                            "replacements": replacements,
                        })
                    except Exception as error:
                        report["failures"].append({
                            **label,
                            "error": f"{type(error).__name__}: {error}",
                            "traceback": traceback.format_exc(limit=6),
                        })
    report["elapsed_s"] = time.monotonic() - started
    report["ok"] = bool(report["runs"]) and not report["failures"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({
            key: len(report[key]) for key in ("runs", "failures", "inputs_rejected")
        })
    )
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
