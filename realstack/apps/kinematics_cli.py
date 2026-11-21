"""Read-only nominal-model diagnostics; never constructs a hardware session."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from realstack.config.loader import load_profile
from realstack.core.errors import ConfigError
from realstack.dynamics.kinematics import IKOptions
from realstack.rpent.calibration import CalibrationArtifact
from realstack.rpent.errors import RPentError

from .rpent_kinematics import NeroKinematicsDiagnostics


def _read_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NERO offline FK/IK diagnostics (no hardware)")
    parser.add_argument("--profile", default="ref")
    parser.add_argument("--robot-serial")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe")
    for name in ("fk", "ik"):
        command = commands.add_parser(name)
        command.add_argument("--frame", choices=("nero_flange", "nero_tcp"), default="nero_flange")
        command.add_argument("--tcp-artifact", help="CalibrationArtifact JSON; required for TCP")
        if name == "fk":
            command.add_argument("--q-rad", nargs=7, type=float, required=True)
        else:
            command.add_argument("--seed-rad", nargs=7, type=float, required=True)
            command.add_argument("--target", required=True, help="JSON with matrix, from_frame, to_frame, translation_unit")
            command.add_argument("--timeout-s", type=float, default=2.0)
            command.add_argument("--max-evaluations", type=int, default=1500)
    args = parser.parse_args(argv)
    try:
        diagnostics = NeroKinematicsDiagnostics(load_profile(args.profile), robot_serial=args.robot_serial)
        if args.command == "describe":
            result = diagnostics.describe()
        else:
            tcp = None if args.tcp_artifact is None else CalibrationArtifact(**_read_json(args.tcp_artifact))
            if args.command == "fk":
                result = diagnostics.fk(args.q_rad, frame=args.frame, tcp=tcp)
            else:
                target = _read_json(args.target)
                if not isinstance(target, dict) or (
                    target.get("from_frame") != args.frame
                    or target.get("to_frame") != "nero_base"
                    or target.get("translation_unit") != "m"
                ):
                    raise ValueError("target must explicitly map the requested flange/TCP frame to nero_base in metres")
                result = diagnostics.inverse(
                    target["matrix"], args.seed_rad, frame=args.frame, tcp=tcp,
                    options=IKOptions(timeout_s=args.timeout_s, max_evaluations=args.max_evaluations),
                )
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0 if result.get("success", True) else 1
    except (ConfigError, RPentError, OSError, ValueError, TypeError, KeyError) as exc:
        error = {"message": str(exc), "type": type(exc).__name__}
        if isinstance(exc, RPentError):
            error["code"] = exc.code.value
        print(json.dumps({
            "error": error, "q_rad": None, "diagnostic_only": True,
            "hardware_validated": False, "motion_authorized": False, "path_validated": False,
        }, ensure_ascii=False, allow_nan=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
