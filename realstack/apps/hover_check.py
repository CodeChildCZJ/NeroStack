"""`python -m realstack.apps.hover_check`: physical check of calibration + TCP by hovering over board corners (6a, 2026-11-16).

The board lies flat on the table anywhere the high camera sees it. The script:
  1. Detects the board in one high-camera frame (cam-service) -> corner positions in base via the candidate
     T_base_cam_high and K_cam_high (calib/artifacts_candidate). The high camera is independent of the wrist camera.
  2. Targets = 4 outer inner-corners + board centre, tip HEIGHT above the board (default 0.10 m), tool pointing down.
  3. IK (numerical, FK with the D57 zero offsets; commands stay raw joint readings) from the calibration poses as seeds.
     TCP = flange_link + TIP along the flange z (flange_link = link7 (0.031, 0, -0.0235), its z = link7 +x;
     TIP default 0.144 m from the gripper xacro) -- an assumption this run checks.
  4. Safety = gravity_check unchanged: limits (1.5 deg margin), flange / wrist-centre >= 0.25 m and elbow >= 0.05 m at
     every pose, >= 0.20 m along every leg, legs > 25 deg via SAFE_HOME, HomeMover timeout -> freeze. Speed 10%.
     With the tool pointing down the tip is ~0.17 m below link7, so HEIGHT 0.10 m keeps the floors satisfied.
  5. At each target: hold --hold-s, save a high frame (evidence) and print the target. The person at the e-stop checks
     with a ruler how far the tip is from the corner horizontally (numbering in targets.png).
--plan-only: detect + IK + safety checks, no arm. --fake: fake arm (cameras still from cam-service unless --fake-cam).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from realstack.perception import chessboard_chain as cc

FLANGE_IN_L7 = np.array([0.031, 0.0, -0.0235])


class StaleFeedback(RuntimeError):
    pass


class StaleGuardArm:
    """a7 2026-11-16: the follower CAN link drops intermittently and realstack then serves frozen readings as live.
    While a move is in progress (armed), q bit-identical for >= stale_s means the link is down -> raise, caller freezes."""

    def __init__(self, arm, clock, stale_s: float = 1.5):
        self._arm, self._clock, self.stale_s = arm, clock, stale_s
        self.armed = False
        self._last, self._since = None, None

    def arm_guard(self, on: bool) -> None:
        self.armed, self._last, self._since = on, None, None

    def read(self):
        st = self._arm.read()
        if self.armed:
            q = np.asarray(st.q, float)
            now = self._clock.now()
            if self._last is None or not np.array_equal(q, self._last):
                self._last, self._since = q.copy(), now
            elif now - self._since >= self.stale_s:
                raise StaleFeedback(f"joint feedback frozen for {now - self._since:.1f} s during a move (CAN link down?)")
        return st

    def __getattr__(self, name):
        return getattr(self._arm, name)


def tip_in_l7(tip_m: float) -> np.ndarray:
    return FLANGE_IN_L7 + np.array([tip_m, 0.0, 0.0])     # flange z == link7 +x


def solve_ik(p_target, seeds_rad, fk, offs, lim_rad, tip_m, q_ref, margin_rad=math.radians(3.0)):
    from scipy.optimize import least_squares
    t7 = np.r_[tip_in_l7(tip_m), 1.0]
    lo, hi = lim_rad[:, 0] + margin_rad, lim_rad[:, 1] - margin_rad

    def res(q, seed):
        A = fk.link_transforms(q + offs)["link7"]
        p = (A @ t7)[:3]
        ax = A[:3, 0]
        return np.r_[(p - p_target) * 100.0, (ax - np.array([0, 0, -1.0])) * 2.0, (q - q_ref) * 0.05]

    best = None
    for s in seeds_rad:
        s = np.clip(s, lo + 1e-6, hi - 1e-6)
        r = least_squares(res, s, args=(s,), bounds=(lo, hi), max_nfev=400)
        A = fk.link_transforms(r.x + offs)["link7"]
        perr = float(np.linalg.norm((A @ t7)[:3] - p_target))
        aerr = float(np.degrees(np.arccos(np.clip(-A[2, 0], -1, 1))))
        # accurate solutions first; among them the one closest to q_ref (median calibration pose: camera over the board)
        ok = perr <= 0.002 and aerr <= 5.0
        cand = ((0 if ok else 1), float(np.max(np.abs(r.x - q_ref))) if ok else perr + aerr * 0.001, r.x, perr, aerr)
        if best is None or cand[:2] < best[:2]:
            best = cand
    return best[2], best[3], best[4]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m realstack hover-check", description=__doc__.split("\n")[0])
    ap.add_argument("--calibration-root", type=Path,
                    default=Path(os.environ.get("NERO_CALIBRATION_ROOT", "calibration")),
                    help="calibration artifacts directory (or NERO_CALIBRATION_ROOT)")
    ap.add_argument("--profile", default="bench_ref")
    ap.add_argument("--cam-profile", default="collect_software")
    ap.add_argument("--T-high", default=None)
    ap.add_argument("--K-high", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--height", type=float, default=0.10, help="tip height above the board (m)")
    ap.add_argument("--tip", type=float, default=0.144, help="TCP distance along the flange z from flange_link (m)")
    ap.add_argument("--hold-s", type=float, default=25.0)
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--move-timeout", type=float, default=60.0)
    ap.add_argument("--tol-deg", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("runs/hover_check"))
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--fake-cam", action="store_true")
    ap.add_argument("--image", default=None, help="use this saved high-camera image instead of the live frame (testing)")
    a = ap.parse_args(argv)
    defaults = {
        "T_high": "artifacts_candidate/T_base_cam_high.json",
        "K_high": "artifacts_candidate/K_cam_high.json",
        "seeds": "results/chain_all_r2board_d/samples.json",
    }
    for name, relative in defaults.items():
        path = Path(getattr(a, name) or a.calibration_root / relative)
        if not path.is_file():
            ap.error(f"missing {name} file: {path}; select --calibration-root or pass explicit files")
        setattr(a, name, str(path))
    return a


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    from realstack.apps import gravity_check as gc
    from realstack.config.calib import load_joint_limits, load_joint_zero_offsets, load_safe_home
    from realstack.config.loader import load_profile
    from realstack.core.clock import MonotonicClock
    from realstack.dynamics.gravity import GravityModel, default_urdf_path
    from realstack.hw.cameras.factory import make_cameras
    import cv2

    say = print
    a.out.mkdir(parents=True, exist_ok=True)
    spec = cc.ChessboardSpec(8, 6, 0.038)

    Th = json.loads(Path(a.T_high).read_text(encoding="utf-8"))["payload"]
    T_base_high = np.asarray(Th["matrix"], float)
    Kp = json.loads(Path(a.K_high).read_text(encoding="utf-8"))["payload"]
    K, dist = np.asarray(Kp["K"], float), np.asarray(Kp["distortion_coeffs"], float)
    offs = load_joint_zero_offsets()
    fk = GravityModel.from_urdf(default_urdf_path(), payload=None)
    profile = load_profile(a.profile, [])
    lim = np.asarray(load_joint_limits(profile.safety.joint_limits_file), float)
    q_home, _ = load_safe_home(profile.safe_home_file)
    q_home = np.asarray(q_home, float)[:7]
    seeds = [np.radians(s["q_deg"]) for s in json.loads(Path(a.seeds).read_text())]
    q_ref = np.median(np.asarray(seeds), axis=0)
    seeds.append(q_home)

    # 1. board from the high camera
    clock = MonotonicClock()
    if a.fake_cam:
        import realstack.hw.fake.camera  # noqa: F401
    cams = make_cameras(load_profile(a.cam_profile, []).hardware, clock,
                        **({"kind": "fake"} if a.fake_cam else {"source": "service"}))
    cam_h = cams["high"]
    cam_h.open()
    try:
        rgb = None if a.image is None else cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
        for _ in range(0 if rgb is not None else 40):
            try:
                rgb = cam_h.read().value.rgb
                break
            except Exception:  # noqa: BLE001
                clock.sleep_until(clock.now() + 0.1)
        if rgb is None:
            say("[hover] no high-camera frame (is cam-service running?)")
            return 2
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        c = cc.detect_corners(bgr, spec)
        if c is None:
            cv2.imwrite(str(a.out / "high_no_board.png"), bgr)
            say(f"[hover] high camera does not see the full board; frame saved to {a.out}")
            return 2
        T_hb = cc.pose_from_corners(c, K, dist, spec)["T_cam_board"]
        T_bb = T_base_high @ T_hb
        obj = cc.object_points(spec)
        n, cols = spec.n, spec.cols
        idx = {"1": 0, "2": cols - 1, "3": n - 1, "4": n - cols}
        ctr_obj = np.array([(spec.cols - 1) * spec.square_m / 2, (spec.rows - 1) * spec.square_m / 2, 0])
        pts = {k: (T_bb @ np.r_[obj[i], 1])[:3] for k, i in idx.items()}
        pts["5"] = (T_bb @ np.r_[ctr_obj, 1])[:3]
        normal = T_bb[:3, 2]
        say(f"[hover] board in base: centre {np.round(pts['5'], 3)} m, normal {np.round(normal, 2)} "
            f"(tilt {np.degrees(np.arccos(abs(normal[2]))):.1f} deg)")
        img = bgr.copy()
        uv = {k: c[i] for k, i in idx.items()}
        pc, _ = cv2.projectPoints(ctr_obj.reshape(1, 3), cv2.Rodrigues(T_hb[:3, :3])[0], T_hb[:3, 3], K, dist)
        uv["5"] = pc.reshape(2)
        for k, p in uv.items():
            cv2.circle(img, tuple(int(v) for v in p), 8, (0, 0, 255), -1)
            cv2.putText(img, k, (int(p[0]) + 10, int(p[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imwrite(str(a.out / "targets.png"), img)

        # 2-3. targets + IK
        z_up = np.array([0, 0, 1.0])
        targets = []
        for k in ("1", "2", "3", "4", "5"):
            pt = pts[k] + a.height * z_up
            q, perr, aerr = solve_ik(pt, seeds, fk, offs, lim, a.tip, q_ref)
            say(f"[hover] target {k}: tip -> {np.round(pt, 3)} m  IK err {perr * 1000:.1f} mm, tool tilt {aerr:.1f} deg, "
                f"q={np.round(np.degrees(q), 1).tolist()}")
            if perr > 0.002 or aerr > 5.0:
                say(f"[hover] target {k}: IK not accurate enough; dropped")
                continue
            targets.append((k, q, pt))
        if not targets:
            say("[hover] no reachable targets")
            return 2
        # nearest-neighbour order in joint space
        order = [targets.pop(0)]
        while targets:
            j = int(np.argmin([np.max(np.abs(t[1] - order[-1][1])) for t in targets]))
            order.append(targets.pop(j))

        # 4. safety
        poses = [gc.PoseSpec("SAFE_HOME", q_home.copy(), {})] + [gc.PoseSpec(f"t{k}", q, {"source": "hover_check"})
                                                                for k, q, _ in order]
        probs = gc.validate_poses(poses, q_home, lim, direct_max_deg=25.0)
        while probs and len(poses) > 2:
            # greedy: drop the target whose removal leaves the fewest safety problems (checks themselves unchanged)
            say("[hover] gravity_check safety checks fail:\n  " + "\n  ".join(probs[:10]))
            trial = []
            for i in range(1, len(poses)):
                sub = poses[:i] + poses[i + 1:]
                trial.append((len(gc.validate_poses(sub, q_home, lim, direct_max_deg=25.0)), i))
            _, i = min(trial)
            say(f"[hover] dropping {poses[i].name}")
            order = [t for t in order if f"t{t[0]}" != poses[i].name]
            poses = poses[:i] + poses[i + 1:]
            probs = gc.validate_poses(poses, q_home, lim, direct_max_deg=25.0)
        if probs or len(order) < 2:
            say("[hover] not enough safe targets; not running:\n  " + "\n  ".join(probs[:20]))
            return 2
        legs = gc.plan_legs(poses, 25.0)
        say(f"[hover] plan OK: {len(order)} targets, {len(legs)} legs "
            f"({sum(1 for lg in legs if lg.pose_index is None)} via SAFE_HOME), speed {a.speed}%, "
            f"numbering in {a.out / 'targets.png'}")
        (a.out / "plan.json").write_text(json.dumps({
            "targets": {k: {"tip_base_m": pt.tolist(), "q_deg": np.degrees(q).tolist()} for k, q, pt in order},
            "height_m": a.height, "tip_m": a.tip, "board_T_base": T_bb.tolist(),
            "T_high": a.T_high, "K_high": a.K_high}, indent=1))
        if a.plan_only:
            say("[hover] --plan-only: not connecting to the arm")
            return 0

        # 5. run
        from realstack.control.home import HomeMover
        sess = gc._DirectSession(*gc._fake_hw(q_home, None, clock)) if a.fake else gc._real_session(profile, clock)
        status = "ok"
        with sess as s:
            arm = StaleGuardArm(s.arm, clock)
            first = gc.path_problems(np.asarray(arm.read().q, float), q_home)
            if first:
                say("[hover] path from the current pose to SAFE_HOME fails the height check; not moving:\n  " + "\n  ".join(first))
                return 2
            arm.set_speed_percent(int(a.speed))
            moving = False
            try:
                for leg in legs + [gc.Leg(q_home, "SAFE_HOME (end)", None)]:
                    say(f"[hover] -> {leg.label}")
                    moving = True
                    arm.arm_guard(True)
                    r = HomeMover(arm, None, 0.0, clock, tol_rad=math.radians(a.tol_deg), timeout_s=a.move_timeout).go(leg.target, None)
                    arm.arm_guard(False)
                    moving = False
                    if not r.reached:
                        say(f"[hover] not reached: {leg.label}, max err {math.degrees(r.max_err_rad):.2f} deg; freezing")
                        gc._freeze(arm, say)
                        status = "timeout"
                        break
                    if leg.pose_index is None or leg.pose_index == 0:
                        continue
                    k, q_t, pt = order[leg.pose_index - 1]
                    say(f"[hover] *** AT TARGET {k} *** tip should be {a.height * 100:.0f} cm straight above corner {k}; "
                        f"holding {a.hold_s:.0f} s")
                    t0 = clock.now()
                    clock.sleep_until(t0 + 1.5)
                    try:
                        fr = cam_h.read()
                        cv2.imwrite(str(a.out / f"at_{k}_high.png"), cv2.cvtColor(fr.value.rgb, cv2.COLOR_RGB2BGR))
                    except Exception:  # noqa: BLE001
                        pass
                    q_m = np.asarray(arm.read().q, float)
                    A = fk.link_transforms(q_m + offs)["link7"]
                    (a.out / f"at_{k}.json").write_text(json.dumps({"q_meas_deg": np.degrees(q_m).tolist(),
                                                                    "tip_pred_base_m": (A @ np.r_[tip_in_l7(a.tip), 1])[:3].tolist(),
                                                                    "target_base_m": pt.tolist()}))
                    clock.sleep_until(t0 + a.hold_s)
            except StaleFeedback as e:
                # NOT gc._freeze: it would command the frozen (old) reading and drive the arm back. Send nothing more;
                # the last commanded target already passed the safety checks. The person at the e-stop decides.
                arm.arm_guard(False)
                say(f"[hover] STOP: {e}. No further commands are sent; check the CAN link, use the e-stop if needed.")
                status = "stale_feedback"
            except KeyboardInterrupt:
                arm.arm_guard(False)
                if moving:
                    gc._freeze(arm, say)
                status = "interrupted"
            finally:
                if status != "stale_feedback":
                    try:
                        arm.set_speed_percent(int(profile.hardware.speed_percent))
                    except Exception as e:  # noqa: BLE001
                        say(f"[hover] restoring speed failed: {e!r}")
        say(f"[hover] done ({status}); evidence in {a.out}")
        return 0 if status == "ok" else 1
    finally:
        try:
            cam_h.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(main())
