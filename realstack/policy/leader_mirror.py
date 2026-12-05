"""主臂镜像 <-> 控制环 / 仲裁器 协调 (DAgger 方案 A ①, 2026-11-19)。硬件状态机见 hw/nero/leader_mirror.py。

流程 (czj 11-19 定: 键盘 t / b; 切换期间从臂停住可以; 交还后主臂立即恢复跟随; 夹爪扳机不做相对映射, 人自己对上):
  策略执行 (活动来源 POLICY):   主臂 TRACKING, 每拍跟随从臂实测 q。
  按 t (takeover):              主臂还没到 DRAG -> 先 state.hold("leader_mirror") 让从臂停住, 仲裁器照常收到 takeover ->
                                HOLD 中排队 (Arbiter._request 原有逻辑, resume 时重查对齐) -> 主臂 CONVERGE -> TO_DRAG。
  主臂 DRAG 且总线确认:          由本协调器 resume (只 resume 自己 hold 的那次) -> 仲裁器执行排队的切换 (对齐检查 5 deg /
                                10 mm, 主臂已收敛所以关节能过; 夹爪扳机靠人对上) + 混合过渡 -> TELEOP。
                                对齐被拒 (多半是夹爪扳机没对上) -> 仲裁器自己转回 HOLD (原因 REJECT_REASON), 每秒打对齐
                                提示; 人对好后再按 t -> 本协调器认领这次 HOLD 并在排队后 resume (重查对齐)。
                                其他原因的 HOLD (人按 h / 相机断图 / 力矩) 一律不碰, 照旧要人按 r。
  按 b (handback):              仲裁器照常切回 POLICY (混合过渡); 本协调器见到活动来源 = POLICY 且主臂在 DRAG -> request_track。
  主臂镜像 FAULT:               一次 state.hold + 打印; 之后不再自动 resume, 接管退回手动对位 (原有对齐提示)。
不变量: 只 resume 自己 hold 的那次 (hold 原因被别处改写 / FAULT / 人已 resume 都不碰); 不绕过 HOLD, 不跳过对齐检查。
"""
from __future__ import annotations

import dataclasses

from realstack.core.types import Source
from realstack.safety.state import SafetyMode

HOLD_REASON = "leader_mirror: 主臂切到零力拖动中"
REJECT_REASON = "switch to teleop rejected at resume"   # = Arbiter._apply_pending 对齐被拒时的 hold 原因


class MirrorCoordinator:
    def __init__(self, mirror, say=print):
        self.mirror = mirror
        self.say = say
        self._our_hold = False          # 当前 HOLD 是我们为接管 hold 的
        self._fault_reported = False
        self._want_drag = False         # 人按了 t, 接管还没落地 (排队中 / 对齐被拒等人对扳机): 不许把主臂拉回跟随

    def before_intervention(self, ev, state, arbiter):
        """控制环把干预分发给仲裁器之前调用; 返回要交给仲裁器的事件 (可能改写)。
        takeover 且主臂还不能拖 -> 先让从臂停住, 并给事件加 force: 仲裁器 _request 先查对齐再看 HOLD, 按 t 那一刻主臂
        还没收敛 (跟随有滞后), 不加 force 会被当场拒绝、什么都不排队, 从臂就一直停在我们的 HOLD 里。HOLD 中 force 只影响
        "排队" —— 仲裁器排队时丢弃 force, resume 时一律重查对齐 (Arbiter._request 原有约定), 所以对齐检查不会被绕过。
        只在本协调器确认处于 HOLD 时才加 force (RUNNING 下 force = 跳过对齐直接切, 绝不能加)。"""
        if ev.action == "align":
            self._align(arbiter)
            return ev
        if ev.action != "takeover" or self.mirror.state.value == "fault":
            return ev
        if getattr(arbiter, "active", None) is Source.TELEOP:
            return ev
        if self.mirror.drag_ready:
            if state.mode is SafetyMode.HOLD and getattr(state, "reason", None) in (HOLD_REASON, REJECT_REASON):
                self._our_hold = True    # 对齐被拒后人再按 t: 只认领 "我们 / 对齐被拒" 造成的 HOLD, 排队后 resume 重查对齐
                return self._queued(ev, state)
            return ev
        self._want_drag = True
        if state.mode is SafetyMode.RUNNING:
            state.hold(HOLD_REASON)
            self._our_hold = True
        if self.mirror.request_drag():
            self.say("[realstack] 接管: 从臂已停住, 主臂收敛到从臂姿态后切成零力拖动 (约 1-2 s), 好了自动交给你")
        return self._queued(ev, state)   # 别处的 HOLD (人按 h 等) 中也排队: resume 仍要人按 r, 且 resume 时重查对齐

    def _align(self, arbiter) -> None:
        """a 键: 未接管时主臂 (零力拖动中) 重新受控对到从臂姿态。撤销进行中的接管意图 (排队的切换由仲裁器 TTL 过期)。"""
        m = self.mirror
        if getattr(arbiter, "active", None) is Source.TELEOP:
            self.say("[realstack] a 无效: 正在人工接管 (主臂带从臂); 先按 b 交还")
            return
        if m.state.value in ("tracking", "to_controlled"):
            self.say("[realstack] 主臂已在自动对齐 / 跟随从臂")
            return
        if m.state.value != "drag":
            self.say(f"[realstack] a 暂时无效: 主臂镜像状态 {m.state.value}")
            return
        self._want_drag = False
        if getattr(arbiter, "_pending", None) is not None:
            arbiter._pending = None      # 撤销排队的接管 (不然 resume 时会切过去, 而主臂已不在拖动)
        if m.request_track():
            self.say("[realstack] a: 主臂自动对齐到从臂姿态, 对好后按 t 接管")

    @staticmethod
    def _queued(ev, state):
        if state.mode is not SafetyMode.HOLD:
            return ev
        return dataclasses.replace(ev, data={**(ev.data or {}), "force": True})

    def on_tick(self, snap, state, arbiter) -> None:
        """每拍 (干预分发之后、HOLD->RUNNING 检测之前) 调用。"""
        m = self.mirror
        ref = arbiter.grip_align_ref() if hasattr(arbiter, "grip_align_ref") else None   # 11-22: 跟命令 (见 LeaderMirrorCfg.grip_ref)
        m.step(snap.arm.value.q, getattr(snap.arm.value, "gripper", None) if ref is None else ref)   # 后台模式只投递, 不碰 SDK
        if m.state.value == "fault":
            if not self._fault_reported:
                self._fault_reported = True
                state.hold(f"leader_mirror fault: {m.last_error}")
            self._our_hold = False
            return
        if self._fault_reported:                        # 可恢复 FAULT 已回 DRAG (主臂 CAN 短暂静默后恢复, 11-19)
            self._fault_reported = False
            if state.mode is SafetyMode.HOLD and getattr(state, "reason", None) == HOLD_REASON:
                self._our_hold = True                   # 接管中途断的: 重新认领 HOLD, 排队的切换还在就继续 (resume 重查对齐)
        active = getattr(arbiter, "active", None)
        if active is Source.TELEOP:
            self._want_drag = False                     # 接管已落地; 交还 (-> POLICY) 后恢复跟随
        elif self._want_drag and state.mode is SafetyMode.RUNNING and getattr(arbiter, "_pending", None) is None \
                and not self._our_hold:
            self._want_drag = False                     # 人放弃接管 (按 r 后切换被拒 / 排队过期) -> 恢复跟随
        if self._our_hold:
            if state.mode is not SafetyMode.HOLD:      # 人已 resume / 别处转 FAULT: 不再归我们管
                self._our_hold = False
            elif m.drag_ready and getattr(arbiter, "_pending", None) is not None:
                self._our_hold = False
                state.resume()                          # 控制环检测到 HOLD->RUNNING -> _on_resume; 仲裁器执行排队切换
                return
        # HOLD 时也跟随 (11-19 上机: 腕相机断 -> 一启动就 HOLD -> 主臂从不对准, 操作员看到一排超限)。从臂停着, 主臂对过去,
        # 人按 h / 出故障停下时照样能对准接管。只排除 FAULT。
        if active is Source.POLICY and m.state.value == "drag" and not self._our_hold and not self._want_drag \
                and state.mode is not SafetyMode.FAULT:
            if m.request_track():
                self.say("[realstack] 主臂恢复跟随从臂 (受控)")

    def close(self) -> bool:
        return self.mirror.close()
