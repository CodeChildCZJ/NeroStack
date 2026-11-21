"""冻结参照 (只读, 永不修改): 旧 UI 录制线程的"单拍决策"纯函数版。

来源: nero_data_ui/controllers/recorder_controller.py @ commit 3f3693e532ad6b5c2bb10b70e4dcd397fc079df5,
      取自 HEAD 树 (git show 3f3693e:<path>), 非工作区; 该文件在 3f3693e 与 HEAD 0aa802a 之间无改动,
      主工作区版本与之一致。摘自 `_RecordThread._run_loop` 源 L188-238
      (snapshot 拉取之后、`recorder.add_frame` 之前的全部判定与组帧)。

对标: nero_data_ui/controllers/recorder_controller.py::_RecordThread._run_loop 单拍。
差异 (只为可测, 判定逻辑与阈值逐行不改):
  * snapshot / 从臂夹爪 / 上次 frame_idx / 当前 monotonic 时间全部由参数传入, 不读 hw / time。
  * 源里每个 `continue` 变成返回 `(skip_reason, None, None, None, None)`; reason 字符串是新加的标签。
  * 源里在通过去重后就地更新 `self._last_wrist_idx/_last_high_idx`; 这里不持状态 ——
    返回 skip_reason is None 时, 调用方须把 last_idx_w/last_idx_h 更新为 cam_w_snap.frame_idx /
    cam_h_snap.frame_idx (与源等价)。被 skip 的拍 (含去重 skip) 不更新, 与源一致。
  * deadline 调度、add_frame 异常处理、note_frame、fps 报告不在本函数内 (它们不影响写入内容)。
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:   # pragma: no cover
    cv2 = None


def legacy_record_tick(cam_w_snap, cam_h_snap, leader, follower, follower_grip_mm,
                       last_idx_w, last_idx_h, now):
    """返回 (skip_reason | None, qpos16, action16, rgb_w, rgb_h); skip 时后四项为 None。

    cam_*_snap: 有 .rgb (BGR uint8, 名字沿用旧代码) / .frame_idx / .capture_ts (monotonic) 的对象或 None。
    leader / follower: LeaderSnapshot / FollowerSnapshot (或 None)。
    follower_grip_mm: hw.get_follower_gripper_mm() 的返回 (None = 读不到)。
    now: 源里的 `now_mono = time.monotonic()`。
    """
    ws, hs = cam_w_snap, cam_h_snap
    skip = (None, None, None, None)

    # best-effort:任一缺帧跳过
    if ws is None or ws.rgb is None:
        return ("wrist_missing",) + skip
    if hs is None or hs.rgb is None:
        return ("high_missing",) + skip
    if leader is None or follower is None:
        return ("arm_missing",) + skip

    # P1-1: cam frame age 守门 (200ms)
    now_mono = now
    w_age = now_mono - (ws.capture_ts or now_mono)
    h_age = now_mono - (hs.capture_ts or now_mono)
    if w_age > 0.2 or h_age > 0.2:
        return ("cam_stale",) + skip

    # P1-2: 相位混叠去重 — 至少一个 cam 是新帧才写
    w_new = ws.frame_idx != last_idx_w
    h_new = hs.frame_idx != last_idx_h
    if not (w_new or h_new):
        return ("cam_dup",) + skip

    # BGR → RGB(CamStreamer 给的是 OpenCV 原生 BGR)
    if cv2 is not None:
        rgb_w = cv2.cvtColor(ws.rgb, cv2.COLOR_BGR2RGB)
        rgb_h = cv2.cvtColor(hs.rgb, cv2.COLOR_BGR2RGB)
    else:
        rgb_w = np.ascontiguousarray(ws.rgb[..., ::-1])
        rgb_h = np.ascontiguousarray(hs.rgb[..., ::-1])

    qpos = np.zeros(16, dtype=np.float32)
    qpos[0:7] = follower.joints_deg[:7]
    # v7 copycat 修复: state.grip = follower 实测 (读不到兜底 leader), action.grip = leader 命令
    _fg = follower_grip_mm
    qpos[7] = _fg if _fg is not None else leader.gripper_mm
    action = np.zeros(16, dtype=np.float32)
    action[0:7] = leader.joints_deg[:7]
    action[7] = leader.gripper_mm

    return None, qpos, action, rgb_w, rgb_h
