"""原始采集数据查看 + 清洗标记 (B raw: episode_N/camera/color/<cam>/<ts>.jpg + arm/jointState/<master|puppet>/<ts>.json)。

2026-11-21 czj: 采集界面 Browser 只认 LeRobot, 原始数据要传 A800 转完才能看; 采完一批想在本机马上逐条过、标坏条 / 裁头尾。
对标: LeRobot `visualize_dataset` (按 episode 逐帧看两路相机 + 状态曲线) / rosbag rqt_bag (时间轴拖动 + 标记);
差异: 直接读原始目录, 不转换; 一帧一读 (不预载图片, 笔记本内存紧); 只做标记, 真正挪文件走 --apply (默认只打印计划)。
      标记存在批次目录**外面** `<批次>__review.json` (批次目录里多出非 episode 文件会让 A800 data_sync 崩, build_mix 会挪走)。
      清洗 = 挪到 `<批次>__rejected/` (不删; 坏条整条挪, 裁剪挪掉 [入点, 出点] 以外的帧文件), 编号不重排 (build_mix 本就重新编号)。

用法: python -m realstack view-raw nero_data/raw/socket/v1 [--start 12]
      python -m realstack view-raw nero_data/raw/socket/v1 --apply [--yes]
按键: 空格 播放/暂停 | 左右 (或 a/d) 逐帧 | , . 跳 1 s | 上下 (或 w/s) 上一条/下一条 | 1-4 播放速度 x1/x2/x4/x8
      x 标坏条 (再按取消) | [ 设入点 | ] 设出点 | c 清裁剪 | q / Esc 退出 (标记每次改动即存盘)
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAMS = ("cam_high", "cam_wrist")
TILE_W, TILE_H = 640, 480
FOOT_H = 150
# Windows cv2.waitKeyEx 方向键码
K_LEFT, K_UP, K_RIGHT, K_DOWN = 2424832, 2490368, 2555904, 2621440


def stamp(p: Path) -> float:
    """文件名时间戳 (单调秒, 如 148968.088590)。"""
    return float(p.stem)


def list_episodes(batch: Path) -> list[Path]:
    eps = [p for p in batch.iterdir() if p.is_dir() and p.name.startswith("episode_")]
    return sorted(eps, key=lambda p: int(p.name.split("_", 1)[1]))


def _flange_z_m(q_deg: np.ndarray) -> np.ndarray | None:
    """NERO 法兰高度 (m); pyAgxArm 不在就返回 None (只影响一行显示)。"""
    try:
        from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh
    except Exception:
        return None
    mdh = list(get_mdh("nero"))
    return np.array([fk_from_mdh(mdh, [math.radians(x) for x in row[:7]])[2] for row in q_deg])


@dataclass
class Episode:
    path: Path
    t: np.ndarray                 # 时间轴 = cam_high 帧时间 (s, 绝对)
    frames: dict                  # cam -> list[Path] (按时间)
    frame_t: dict                 # cam -> np.ndarray
    arm_t: np.ndarray
    master: np.ndarray            # (N, 8) deg + 夹爪 mm
    puppet: np.ndarray
    z: np.ndarray | None          # 从臂法兰高度 (m), 与 arm_t 对齐

    @property
    def name(self) -> str:
        return self.path.name

    def __len__(self) -> int:
        return len(self.t)

    def arm_index(self, i: int) -> int:
        k = int(np.searchsorted(self.arm_t, self.t[i]))
        return min(max(k, 0), len(self.arm_t) - 1)

    def frame_path(self, cam: str, i: int) -> Path | None:
        ft = self.frame_t.get(cam)
        if ft is None or len(ft) == 0:
            return None
        k = int(np.searchsorted(ft, self.t[i]))
        if k > 0 and (k == len(ft) or abs(ft[k - 1] - self.t[i]) <= abs(ft[k] - self.t[i])):
            k -= 1
        return self.frames[cam][min(k, len(ft) - 1)]


def _read_arm(d: Path) -> tuple[np.ndarray, np.ndarray]:
    files = sorted(d.glob("*.json"), key=stamp)
    t = np.array([stamp(f) for f in files])
    q = np.array([json.loads(f.read_text(encoding="utf-8"))["position"][:8] for f in files], np.float64)
    return t, q.reshape(-1, 8)


def load_episode(ep: Path, with_z: bool = True) -> Episode:
    frames, frame_t = {}, {}
    for cam in CAMS:
        fs = sorted((ep / "camera" / "color" / cam).glob("*.jpg"), key=stamp)
        frames[cam], frame_t[cam] = fs, np.array([stamp(f) for f in fs])
    if len(frame_t["cam_high"]) == 0:
        raise ValueError(f"{ep}: cam_high 没有帧")
    mt, mq = _read_arm(ep / "arm" / "jointState" / "master")
    pt, pq = _read_arm(ep / "arm" / "jointState" / "puppet")
    if len(pt) == 0:
        raise ValueError(f"{ep}: puppet 没有帧")
    if len(mt) != len(pt):  # 主从各自时间戳; 主臂按从臂时间取最近
        idx = np.clip(np.searchsorted(mt, pt), 0, max(len(mt) - 1, 0))
        mq = mq[idx] if len(mt) else np.zeros_like(pq)
    return Episode(ep, frame_t["cam_high"], frames, frame_t, pt, mq, pq, _flange_z_m(pq) if with_z else None)


# ---------------- 标记 ----------------
def review_path(batch: Path) -> Path:
    return batch.parent / f"{batch.name}__review.json"


class Review:
    """{episode_name: {"bad": bool, "trim": [t_in|None, t_out|None]}}; 每次改动即存盘。"""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def get(self, name: str) -> dict:
        return self.data.get(name, {"bad": False, "trim": [None, None]})

    def _put(self, name: str, rec: dict) -> None:
        if not rec["bad"] and rec["trim"] == [None, None]:
            self.data.pop(name, None)
        else:
            self.data[name] = rec
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    def toggle_bad(self, name: str) -> bool:
        rec = dict(self.get(name)); rec["bad"] = not rec["bad"]; self._put(name, rec)
        return rec["bad"]

    def set_trim(self, name: str, which: int, t: float | None) -> None:
        rec = dict(self.get(name)); trim = list(rec["trim"]); trim[which] = t
        if trim[0] is not None and trim[1] is not None and trim[0] >= trim[1]:
            raise ValueError("in must be before out")  # 显示在 cv2 画面里, 只能 ASCII
        rec["trim"] = trim; self._put(name, rec)


# ---------------- 清洗 ----------------
def plan_apply(batch: Path, review: Review) -> list[tuple[str, Path, Path]]:
    """-> [(说明, 源, 目标)]; 坏条整条挪, 裁剪挪掉入出点以外的帧文件 (jpg + json)。"""
    rej = batch.parent / f"{batch.name}__rejected"
    plan = []
    for name, rec in sorted(review.data.items()):
        ep = batch / name
        if not ep.is_dir():
            continue
        if rec.get("bad"):
            plan.append(("坏条", ep, rej / name))
            continue
        t_in, t_out = rec.get("trim", [None, None])
        if t_in is None and t_out is None:
            continue
        lo = -math.inf if t_in is None else t_in
        hi = math.inf if t_out is None else t_out
        for f in sorted(list(ep.glob("camera/color/*/*.jpg")) + list(ep.glob("arm/jointState/*/*.json"))):
            if not (lo <= stamp(f) <= hi):
                plan.append(("裁剪", f, rej / f"{name}__trim" / f.relative_to(ep)))
    return plan


def apply_plan(plan: list[tuple[str, Path, Path]]) -> int:
    for _, src, dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    return len(plan)


# ---------------- 查看器 (按键逻辑与画面分开, 便于测试) ----------------
class Viewer:
    def __init__(self, batch: Path, start: int = 0, loader=load_episode):
        self.batch, self.loader = batch, loader
        self.eps = list_episodes(batch)
        if not self.eps:
            raise ValueError(f"{batch}: 没有 episode_*")
        self.review = Review(review_path(batch))
        self.k = min(max(start, 0), len(self.eps) - 1)
        self.speed, self.playing, self.msg = 1, False, ""
        self._open()

    def _open(self) -> None:
        self.ep = self.loader(self.eps[self.k])
        self.i = 0

    def _seek_time(self, dt: float) -> None:
        self.i = int(np.clip(np.searchsorted(self.ep.t, self.ep.t[self.i] + dt), 0, len(self.ep) - 1))

    def handle_key(self, key: int) -> bool:
        """返回 False = 退出。"""
        ch = chr(key) if 0 <= key < 256 else ""
        n = len(self.ep)
        if key in (27,) or ch == "q":
            return False
        if ch == " ":
            self.playing = not self.playing
        elif key == K_RIGHT or ch == "d":
            self.playing, self.i = False, min(self.i + 1, n - 1)
        elif key == K_LEFT or ch == "a":
            self.playing, self.i = False, max(self.i - 1, 0)
        elif ch == ".":
            self._seek_time(1.0)
        elif ch == ",":
            self._seek_time(-1.0)
        elif key in (K_DOWN,) or ch == "s":
            if self.k < len(self.eps) - 1:
                self.k += 1; self._open(); self.playing = False
        elif key in (K_UP,) or ch == "w":
            if self.k > 0:
                self.k -= 1; self._open(); self.playing = False
        elif ch in "1234":
            self.speed = {"1": 1, "2": 2, "3": 4, "4": 8}[ch]
        elif ch == "x":
            bad = self.review.toggle_bad(self.ep.name)
            self.msg = f"{self.ep.name} {'BAD' if bad else 'OK'}"
        elif ch in "[]":
            try:
                self.review.set_trim(self.ep.name, 0 if ch == "[" else 1, float(self.ep.t[self.i]))
                self.msg = f"{'IN' if ch == '[' else 'OUT'} @ {self.ep.t[self.i] - self.ep.t[0]:.2f}s"
            except ValueError as e:
                self.msg = f"trim rejected: {e}"
        elif ch == "c":
            rec = self.review.get(self.ep.name)
            self.review.set_trim(self.ep.name, 0, None); self.review.set_trim(self.ep.name, 1, None)
            self.msg = "trim cleared" if rec["trim"] != [None, None] else self.msg
        return True

    def tick(self, dt: float) -> None:
        """播放推进 dt 秒 (按 speed)。到末尾停住。"""
        if not self.playing:
            return
        self._seek_time(dt * self.speed)
        if self.i >= len(self.ep) - 1:
            self.playing = False

    # ---- 画面 ----
    def render(self) -> np.ndarray:
        import cv2
        ep, i = self.ep, self.i
        tiles = []
        for cam in CAMS:
            p = ep.frame_path(cam, i)
            img = cv2.imread(str(p)) if p is not None else None
            img = np.zeros((TILE_H, TILE_W, 3), np.uint8) if img is None else cv2.resize(img, (TILE_W, TILE_H))
            cv2.putText(img, cam, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(img)
        canvas = np.vstack([np.hstack(tiles), np.full((FOOT_H, 2 * TILE_W, 3), 30, np.uint8)])
        a = ep.arm_index(i)
        rec = self.review.get(ep.name)
        t0, T = ep.t[0], ep.t[-1] - ep.t[0]
        z = "" if ep.z is None else f"  z {ep.z[a] * 100:5.1f}cm"
        line1 = (f"{ep.name} ({self.k + 1}/{len(self.eps)})  t {ep.t[i] - t0:5.2f}/{T:.2f}s  frame {i + 1}/{len(ep)}"
                 f"  x{self.speed}{'  PLAY' if self.playing else ''}")
        line2 = f"grip leader {ep.master[a, 7]:5.1f}mm  follower {ep.puppet[a, 7]:5.1f}mm{z}"
        trim = rec["trim"]
        tr = "-".join("..." if x is None else f"{x - t0:.2f}" for x in trim)
        line3 = f"{'BAD' if rec['bad'] else 'ok'}  trim [{tr}]  {self.msg}"
        y = TILE_H
        for k, (txt, col) in enumerate(((line1, (255, 255, 255)), (line2, (200, 255, 200)),
                                        (line3, (80, 80, 255) if rec["bad"] else (200, 200, 200)))):
            cv2.putText(canvas, txt, (10, y + 26 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
        # 时间轴: 夹爪曲线 (主 黄 / 从 绿) + 裁剪区 + 当前位置
        x0, x1, yb, yt = 10, 2 * TILE_W - 10, y + FOOT_H - 8, y + 92
        def xs(t):
            return int(x0 + (x1 - x0) * (t - t0) / max(T, 1e-6))
        if trim[0] is not None or trim[1] is not None:
            lo = xs(trim[0]) if trim[0] is not None else x0
            hi = xs(trim[1]) if trim[1] is not None else x1
            cv2.rectangle(canvas, (lo, yt), (hi, yb), (70, 70, 70), -1)
        for arr, col in ((ep.master[:, 7], (0, 220, 255)), (ep.puppet[:, 7], (0, 255, 0))):
            pts = np.stack([[xs(t) for t in ep.arm_t],
                            [int(yb - (yb - yt) * min(max(v, 0), 100) / 100) for v in arr]], 1).astype(np.int32)
            cv2.polylines(canvas, [pts], False, col, 1)
        cv2.line(canvas, (xs(ep.t[i]), yt), (xs(ep.t[i]), yb), (0, 0, 255), 2)
        return canvas


def run_view(batch: Path, start: int) -> int:
    import cv2
    v = Viewer(batch, start)
    win = "view-raw (q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    last = time.perf_counter()
    try:
        while True:
            cv2.imshow(win, v.render())
            key = cv2.waitKeyEx(15)
            now = time.perf_counter()
            if key != -1 and not v.handle_key(key):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            v.tick(now - last)
            last = now
    finally:
        cv2.destroyAllWindows()
    bad = [n for n, r in v.review.data.items() if r.get("bad")]
    trims = [n for n, r in v.review.data.items() if not r.get("bad") and r.get("trim") != [None, None]]
    print(f"[view-raw] 标记存在 {v.review.path}; 坏条 {len(bad)} {bad}; 裁剪 {len(trims)} {trims}")
    if bad or trims:
        print(f"[view-raw] 确认后执行清洗: python -m realstack view-raw {batch} --apply --yes")
    return 0


def view_raw_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m realstack view-raw",
                                 description="看原始采集数据 (两路相机 + 夹爪/高度), 标坏条/裁剪, --apply 挪到 <批次>__rejected/")
    ap.add_argument("batch", type=Path, help="批次目录, 如 nero_data/raw/socket/v1")
    ap.add_argument("--start", type=int, default=0, help="从第几条开始 (按 episode 编号排序后的序号)")
    ap.add_argument("--apply", action="store_true", help="按标记清洗 (默认只打印计划)")
    ap.add_argument("--yes", action="store_true", help="配合 --apply: 真的挪文件")
    a = ap.parse_args(argv)
    batch = a.batch.resolve()
    if not batch.is_dir():
        print(f"没有这个目录: {batch}")
        return 2
    if not a.apply:
        return run_view(batch, a.start)
    review = Review(review_path(batch))
    plan = plan_apply(batch, review)
    bad = sorted({p[1].name for p in plan if p[0] == "坏条"})
    ntrim = sum(1 for p in plan if p[0] == "裁剪")
    print(f"[view-raw] 计划: 坏条整条挪走 {len(bad)} {bad}; 裁剪挪走帧文件 {ntrim} 个 -> {batch.parent / (batch.name + '__rejected')}")
    if not a.yes:
        print("[view-raw] 只是计划; 加 --yes 执行")
        return 0
    n = apply_plan(plan)
    print(f"[view-raw] 已挪 {n} 项 (没删, 要恢复就挪回去)")
    return 0
