"""Health tab:硬件状态 + Recent Issues 时间线."""
from collections import deque
from datetime import datetime
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QGroupBox,
    QGridLayout, QListWidget,
)
from nero_data_ui.controllers.hardware_manager import HardwareManager


def _dot(state: str) -> str:
    return {"ok": "🟢", "warn": "🟡", "bad": "🔴", "off": "⚫"}.get(state, "⚫")


class HealthTab(QWidget):
    MAX_ISSUES = 10

    def __init__(self, hw: HardwareManager):
        super().__init__()
        self.hw = hw
        self.issues = deque(maxlen=self.MAX_ISSUES)

        # 7 行状态(label dict 保存,方便更新)
        self.status_labels: dict[str, QLabel] = {}
        rows = [
            ("can",            "CAN bus"),
            ("leader_joints",  "Leader joints"),
            ("leader_grip",    "Leader gripper"),
            ("follower_jnts",  "Follower joints"),
            ("cam_wrist",      "Cam wrist"),
            ("cam_high",       "Cam high"),
            ("master_slave",   "Master/Slave"),
        ]

        # 2026-11-10: realstack software_teleop (主臂单独总线 + 控制循环) 多 5 行
        self._teleop = getattr(hw, "collect_mode", None) == "software_teleop"
        if self._teleop:
            rows += [
                ("teleop_mode",    "Collect mode"),
                ("leader_bus",     "Leader bus (own)"),
                ("follower_bus",   "Follower bus"),
                ("control_loop",   "Control loop"),
                ("safety",         "Safety mode"),
            ]

        status_group = QGroupBox("Hardware Status")
        sg_layout = QGridLayout()
        for i, (key, name) in enumerate(rows):
            sg_layout.addWidget(QLabel(name), i, 0)
            lbl = QLabel(f"{_dot('off')}  -")
            lbl.setStyleSheet("font-family: Consolas, 'Courier New', monospace; font-size: 12px;")
            self.status_labels[key] = lbl
            sg_layout.addWidget(lbl, i, 1)
        status_group.setLayout(sg_layout)

        # Recent Issues
        issues_group = QGroupBox("Recent Issues")
        ig_layout = QVBoxLayout()
        self.issues_list = QListWidget()
        self.issues_list.setStyleSheet(
            "QListWidget { font-family: Consolas, 'Courier New', monospace; font-size: 11px; }"
        )
        ig_layout.addWidget(self.issues_list)
        issues_group.setLayout(ig_layout)

        # 按钮
        btn_row = QHBoxLayout()
        self.btn_refresh = QPushButton("🔄 Refresh")
        self.btn_reconnect = QPushButton("🔌 Reconnect Hardware")
        btn_row.addWidget(self.btn_refresh)
        btn_row.addWidget(self.btn_reconnect)
        btn_row.addStretch(1)
        self.btn_refresh.clicked.connect(self._refresh_now)
        self.btn_reconnect.clicked.connect(self._on_reconnect)
        if self._teleop:   # 这里的 reconnect 在 GUI 线程同步跑; 软件遥操连接含使能 + 慢速对齐 (秒级), 走左下角异步按钮
            self.btn_reconnect.setEnabled(False)
            self.btn_reconnect.setToolTip("软件遥操模式: 用左下角 '🔁 重连' (后台线程, 期间 HOLD 仍可用)")

        # 主 layout
        layout = QVBoxLayout(self)
        layout.addWidget(status_group)
        layout.addWidget(issues_group, 1)
        layout.addLayout(btn_row)

        # 1Hz 刷新 — S5: 不在 __init__ 里 start,改由 on_enter/on_leave 控制,
        # 切到非 Capture 模块后 timer 不再空跑。
        self.timer = QTimer()
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._refresh_now)

        # 订阅错误信号
        self.hw.error_occurred.connect(self._on_error)
        self.hw.health_update.connect(self._on_health_update)

    def on_enter(self):
        """切到 Capture 模块 / 切到 Health 子 tab 时启动 1Hz 刷新."""
        self._refresh_now()
        if not self.timer.isActive():
            self.timer.start()

    def on_leave(self):
        """切走时停 timer,避免离开 Capture 模块后还在后台抓 health()."""
        if self.timer.isActive():
            self.timer.stop()

    def _refresh_now(self):
        if not self.hw.is_connected():
            for lbl in self.status_labels.values():
                lbl.setText(f"{_dot('off')}  disconnected")
            return
        if hasattr(self.hw, "can_health"):   # realstack: software_teleop 下从臂键取控制循环
            h_can = self.hw.can_health()
        else:
            h_can = self.hw.can.health() if self.hw.can else {}
        h_wrist = self.hw.cam_wrist.health() if self.hw.cam_wrist else {}
        h_high = self.hw.cam_high.health() if self.hw.cam_high else {}
        leader = self.hw.get_leader_snapshot()
        follower = self.hw.get_follower_snapshot()

        self.status_labels["can"].setText(
            f"{_dot('ok')}  ACTIVE  {h_can.get('frame_count', 0)} frames"
        )
        l_alive = h_can.get('leader_joints_alive', False)
        self.status_labels["leader_joints"].setText(
            f"{_dot('ok' if l_alive else 'bad')}  {'alive' if l_alive else 'silent'}"
        )
        if leader is not None:
            self.status_labels["leader_grip"].setText(
                f"{_dot('ok')}  {leader.gripper_mm:.1f}mm"
            )
        else:
            self.status_labels["leader_grip"].setText(f"{_dot('bad')}  silent")
        f_alive = h_can.get('follower_joints_alive', False)
        self.status_labels["follower_jnts"].setText(
            f"{_dot('ok' if f_alive else 'bad')}  {'alive' if f_alive else 'silent'}"
        )
        self.status_labels["cam_wrist"].setText(
            f"{_dot('ok')}  {h_wrist.get('fps_actual', 0):.1f}fps  {h_wrist.get('frame_count', 0)} frames"
        )
        self.status_labels["cam_high"].setText(
            f"{_dot('ok')}  {h_high.get('fps_actual', 0):.1f}fps  {h_high.get('frame_count', 0)} frames"
        )
        # M/S 暂用 leader+follower alive 间接判
        ms_ok = l_alive and f_alive
        self.status_labels["master_slave"].setText(
            f"{_dot('ok' if ms_ok else 'warn')}  {'OK' if ms_ok else 'unknown'}"
        )
        if self._teleop:
            self._refresh_teleop(h_can)

    def _refresh_teleop(self, h_can: dict):
        """software_teleop: 模式 / 两条总线 (自动识别的通道) / 控制环频率 / 安全态。"""
        th = self.hw.teleop_health()
        ch = th.get("channels") or {}
        running = bool(th.get("running"))
        self.status_labels["teleop_mode"].setText(
            f"{_dot('warn' if running else 'off')}  software_teleop  {th.get('profile', '')}"
            + ("  (从臂已使能, 跟随主臂)" if running else "  (未运行)"))
        l_alive = bool(h_can.get("leader_joints_alive", False))
        self.status_labels["leader_bus"].setText(
            f"{_dot('ok' if l_alive else 'bad')}  {ch.get('interface', '')} ch{ch.get('leader', '?')}  "
            f"{'alive' if l_alive else 'silent'}  age={h_can.get('leader_joints_age_ms', -1):.0f}ms")
        f_alive = bool(h_can.get("follower_joints_alive", False))
        self.status_labels["follower_bus"].setText(
            f"{_dot('ok' if f_alive else 'bad')}  {ch.get('interface', '')} ch{ch.get('follower', '?')}  "
            f"{'alive' if f_alive else 'silent'}  (SDK, 控制循环读)")
        hz, target = float(th.get("loop_hz", 0.0) or 0.0), float(th.get("loop_hz_target", 0.0) or 0.0)
        if not running:
            self.status_labels["control_loop"].setText(f"{_dot('off')}  stopped  {th.get('status') or ''}")
        else:
            st = "ok" if target and hz >= 0.85 * target else "warn"
            self.status_labels["control_loop"].setText(
                f"{_dot(st)}  {hz:.1f} / {target:g} Hz  {th.get('backend', '')}  ticks={th.get('ticks', 0)}  "
                f"dataset {th.get('dataset_fps')} fps")
        mode = th.get("safety_mode") or "-"
        self.status_labels["safety"].setText(
            f"{_dot({'RUNNING': 'ok', 'HOLD': 'warn', 'FAULT': 'bad'}.get(mode, 'off'))}  {mode}"
            f"  source={th.get('source') or '-'}")

    def _on_health_update(self, h: dict):
        # HardwareManager 每秒 emit 一次,但我们用 _refresh_now 也直接查 — 防重复
        pass

    def _on_error(self, category: str, detail: str):
        ts = datetime.now().strftime("%H:%M:%S")
        icon = "🔴" if "fail" in category.lower() else "⚠️"
        line = f"{ts}  {icon} {category}: {detail}"
        self.issues.append(line)
        # 重画
        self.issues_list.clear()
        for ln in reversed(list(self.issues)):
            self.issues_list.addItem(ln)

    def _on_reconnect(self):
        # 写一条 issue + 调 hw.reconnect
        ts = datetime.now().strftime("%H:%M:%S")
        self.issues.append(f"{ts}  🔄 manual reconnect requested")
        self.issues_list.clear()
        for ln in reversed(list(self.issues)):
            self.issues_list.addItem(ln)
        try:
            self.hw.reconnect()
        except Exception as e:
            self._on_error("reconnect_failed", repr(e))
