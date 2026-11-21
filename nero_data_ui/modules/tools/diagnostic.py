"""Diagnostic tab — 3 个折叠 group: CAN sniff / M-S sync / USB devices.

策略:复用 HardwareManager 单例(已 sniff CAN + 拿 leader/follower snapshot),
不另起一条 CAN 连接,避免 bus 资源冲突.

- CAN sniff:从 hw.can.health() 读 frame_count 增量做 N 秒采样
- M/S sync:轮询 leader/follower snapshot 做关节差累计
- USB Devices:powershell Get-PnpDevice
"""
import subprocess
import time
from collections import deque
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QObject, QThread, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QPlainTextEdit,
    QProgressBar, QListWidget, QListWidgetItem, QMessageBox,
)

from nero_data_ui.controllers.hardware_manager import HardwareManager
from nero_data_ui.widgets.collapsible import CollapsibleSection


# ---------- CAN sniff helper (复用 hw,采样 frame_count 增量) ----------

class CanSniffWorker(QObject):
    progress = pyqtSignal(int, int)         # elapsed_ms, total_ms
    finished = pyqtSignal(dict)              # {'frames': N, 'fps': X, 'leader_alive': bool, ...}
    error = pyqtSignal(str)

    def __init__(self, hw: HardwareManager, duration_s: float = 3.0):
        super().__init__()
        self.hw = hw
        self.duration_s = duration_s
        self._stop = False

    def run(self):
        try:
            if not self.hw.is_connected() or self.hw.can is None:
                self.error.emit("Hardware not connected — 先在采集 tab 连上硬件")
                return
            h0 = self.hw.can.health()
            f0_total = h0.get("frame_count", 0)
            f0_foll = h0.get("follower_frame_count", 0)
            t0 = time.monotonic()
            total_ms = int(self.duration_s * 1000)
            # 先 emit 一次 progress=0 让 UI 立刻刷 "Running 0.0s"
            self.progress.emit(0, total_ms)
            while not self._stop:
                elapsed = time.monotonic() - t0
                if elapsed >= self.duration_s:
                    break
                self.progress.emit(int(elapsed * 1000), total_ms)
                time.sleep(0.1)
            h1 = self.hw.can.health()
            f1_total = h1.get("frame_count", 0)
            f1_foll = h1.get("follower_frame_count", 0)
            n_total = max(0, f1_total - f0_total)
            n_foll = max(0, f1_foll - f0_foll)
            # leader 帧 = total - follower(其余如 gripper 0x159 也算 leader 侧通讯)
            n_leader_side = max(0, n_total - n_foll)
            fps = n_total / self.duration_s if self.duration_s > 0 else 0.0
            result = {
                "duration_s": self.duration_s,
                "frames": n_total,
                "leader_frames": n_leader_side,
                "follower_frames": n_foll,
                "fps": fps,
                "leader_joints_alive": h1.get("leader_joints_alive", False),
                "follower_joints_alive": h1.get("follower_joints_alive", False),
                "leader_joints_age_ms": h1.get("leader_joints_age_ms", -1),
                "follower_joints_age_ms": h1.get("follower_joints_age_ms", -1),
                "leader_gripper_age_ms": h1.get("leader_gripper_age_ms", -1),
            }
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(repr(e))

    def stop(self):
        self._stop = True


# ---------- M/S sync helper ----------

class MSWorker(QObject):
    progress = pyqtSignal(int, int)              # elapsed_ms, total_ms
    line = pyqtSignal(str)                       # 实时显示一行
    finished = pyqtSignal(dict)                  # {'max_diffs': [7floats], 'samples': N}
    error = pyqtSignal(str)

    def __init__(self, hw: HardwareManager, duration_s: float = 15.0):
        super().__init__()
        self.hw = hw
        self.duration_s = duration_s
        self._stop = False

    def run(self):
        try:
            if not self.hw.is_connected() or self.hw.can is None:
                self.error.emit("Hardware not connected — 先在采集 tab 连上硬件")
                return
            max_diffs = [0.0] * 7
            samples = 0
            t0 = time.monotonic()
            total_ms = int(self.duration_s * 1000)
            self.line.emit(
                "请慢慢拖动 leader 示教器,观察 follower 跟随情况"
            )
            self.line.emit(f"{'t(s)':>5} | J1 lead/foll/diff | J2 | J3 | J4")
            while not self._stop:
                elapsed = time.monotonic() - t0
                if elapsed >= self.duration_s:
                    break
                L = self.hw.get_leader_snapshot()
                F = self.hw.get_follower_snapshot()
                if L is not None and F is not None:
                    samples += 1
                    parts = [f"{elapsed:5.1f} |"]
                    for i in range(7):
                        d = L.joints_deg[i] - F.joints_deg[i]
                        max_diffs[i] = max(max_diffs[i], abs(d))
                        if i < 4:
                            parts.append(
                                f" {L.joints_deg[i]:+5.1f}/{F.joints_deg[i]:+5.1f}/{d:+4.0f} |"
                            )
                    self.line.emit("".join(parts))
                self.progress.emit(int(elapsed * 1000), total_ms)
                time.sleep(0.3)
            self.finished.emit({"max_diffs": max_diffs, "samples": samples})
        except Exception as e:
            self.error.emit(repr(e))

    def stop(self):
        self._stop = True


# ---------- USB devices ----------

def _list_usb_devices() -> list[str]:
    """Get-PnpDevice -PresentOnly (USB only).

    返回每行 "Status  Class  FriendlyName"."""
    try:
        # 限定 USB / Camera / Ports 类避免太多
        ps_cmd = (
            "Get-PnpDevice -PresentOnly | "
            "Where-Object {$_.Class -in 'USB','Camera','Image','Ports','HIDClass'} | "
            "Sort-Object Class, FriendlyName | "
            "Format-Table -AutoSize Status, Class, FriendlyName"
        )
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            capture_output=True, text=True, timeout=10,
        )
        lines = (out.stdout or "").splitlines()
        return [ln for ln in lines if ln.strip()]
    except subprocess.TimeoutExpired:
        return ["[timeout while listing USB devices]"]
    except Exception as e:
        return [f"[error: {e!r}]"]


class DiagnosticTab(QWidget):
    def __init__(self, hw: HardwareManager):
        super().__init__()
        self.hw = hw
        self._can_thread: QThread | None = None
        self._can_worker: CanSniffWorker | None = None
        self._ms_thread: QThread | None = None
        self._ms_worker: MSWorker | None = None

        layout = QVBoxLayout(self)

        # === Group 1: CAN sniff ===
        sec_can = CollapsibleSection("CAN Bus Sniff (3s)", expanded=True)
        c_layout = QVBoxLayout()
        c_top = QHBoxLayout()
        self.btn_can_start = QPushButton("▶ 启动 3s")
        self.btn_can_copy = QPushButton("📋 Copy log")
        c_top.addWidget(self.btn_can_start)
        c_top.addWidget(self.btn_can_copy)
        c_top.addStretch(1)
        self.can_progress = QProgressBar()
        self.can_progress.setMaximum(100)
        self.can_status = QLabel("Idle.")
        self.can_status.setStyleSheet("color: #888;")
        self.can_log = QPlainTextEdit()
        self.can_log.setReadOnly(True)
        self.can_log.setStyleSheet(
            "font-family: Consolas, 'Courier New', monospace; font-size: 12px;"
        )
        self.can_log.setMinimumHeight(120)
        c_layout.addLayout(c_top)
        c_layout.addWidget(self.can_progress)
        c_layout.addWidget(self.can_status)
        c_layout.addWidget(self.can_log)
        sec_can.set_content_layout(c_layout)
        self.btn_can_start.clicked.connect(self._start_can_sniff)
        self.btn_can_copy.clicked.connect(self._copy_can_log)

        # === Group 2: M/S sync ===
        sec_ms = CollapsibleSection("Master/Slave Sync Check (15s)", expanded=False)
        m_layout = QVBoxLayout()
        m_top = QHBoxLayout()
        self.btn_ms_start = QPushButton("▶ 启动 15s")
        m_top.addWidget(self.btn_ms_start)
        m_top.addStretch(1)
        self.ms_progress = QProgressBar()
        self.ms_progress.setMaximum(100)
        self.ms_status = QLabel("Idle.")
        self.ms_status.setStyleSheet("color: #888;")
        self.ms_log = QPlainTextEdit()
        self.ms_log.setReadOnly(True)
        self.ms_log.setStyleSheet(
            "font-family: Consolas, 'Courier New', monospace; font-size: 12px;"
        )
        self.ms_log.setMinimumHeight(160)
        m_layout.addLayout(m_top)
        m_layout.addWidget(self.ms_progress)
        m_layout.addWidget(self.ms_status)
        m_layout.addWidget(self.ms_log)
        sec_ms.set_content_layout(m_layout)
        self.btn_ms_start.clicked.connect(self._start_ms_check)

        # === Group 3: USB devices ===
        sec_usb = CollapsibleSection("USB Devices", expanded=False)
        u_layout = QVBoxLayout()
        u_top = QHBoxLayout()
        self.btn_usb_refresh = QPushButton("🔄 Refresh")
        u_top.addWidget(self.btn_usb_refresh)
        u_top.addStretch(1)
        self.usb_list = QListWidget()
        self.usb_list.setStyleSheet(
            "QListWidget { font-family: Consolas, 'Courier New', monospace; font-size: 11px; }"
        )
        self.usb_list.setMinimumHeight(160)
        u_layout.addLayout(u_top)
        u_layout.addWidget(self.usb_list)
        sec_usb.set_content_layout(u_layout)
        self.btn_usb_refresh.clicked.connect(self._refresh_usb)

        layout.addWidget(sec_can)
        layout.addWidget(sec_ms)
        layout.addWidget(sec_usb)
        layout.addStretch(1)

    # ---- 生命周期 ----

    def on_enter(self):
        pass

    def on_leave(self):
        # 停 worker(避免离开 tab 后继续跑)
        self._stop_can_worker()
        self._stop_ms_worker()

    # ---- CAN sniff ----

    def _start_can_sniff(self):
        if self._can_thread is not None:
            return
        if not self.hw.is_connected():
            QMessageBox.warning(
                self, "Hardware not connected",
                "请先去 采集 tab 等待 / 触发硬件连接(或点击 Reconnect Hardware)。\n"
                "Diagnostic 复用同一个 CAN bus,不会另起一条连接."
            )
            return
        self.can_log.clear()
        self.can_log.appendPlainText("启动 CAN sniff(3s) — 复用 hw.can 健康度增量")
        self.can_progress.setValue(0)
        self.can_status.setText("Running ... 0.0s / 3.0s")
        self.can_status.setStyleSheet("color: #d7ba7d; font-weight: bold;")
        self.btn_can_start.setEnabled(False)

        self._can_thread = QThread(self)
        self._can_worker = CanSniffWorker(self.hw, duration_s=3.0)
        self._can_worker.moveToThread(self._can_thread)
        self._can_thread.started.connect(self._can_worker.run)
        self._can_worker.progress.connect(self._on_can_progress)
        self._can_worker.finished.connect(self._on_can_finished)
        self._can_worker.error.connect(self._on_can_error)
        # cleanup
        self._can_worker.finished.connect(self._cleanup_can)
        self._can_worker.error.connect(self._cleanup_can)
        self._can_thread.start()

    def _on_can_progress(self, elapsed_ms: int, total_ms: int):
        pct = int(elapsed_ms * 100 / max(1, total_ms))
        self.can_progress.setValue(min(100, pct))
        self.can_status.setText(
            f"Running ... {elapsed_ms/1000:.1f}s / {total_ms/1000:.1f}s"
        )

    def _on_can_finished(self, r: dict):
        self.can_progress.setValue(100)
        self.can_status.setText(
            f"Done. {r['frames']} frames in {r['duration_s']:.1f}s ({r['fps']:.1f} Hz)"
        )
        self.can_status.setStyleSheet("color: #4ec9b0; font-weight: bold;")
        lines = [
            f"\n=== CAN sniff done ===",
            f"  duration         = {r['duration_s']:.1f}s",
            f"  total frames     = {r['frames']}  ({r['fps']:.1f} Hz)",
            f"  leader_frames    = {r['leader_frames']}  (含 0x155-7 / 0x170 / 0x159 gripper)",
            f"  follower_frames  = {r['follower_frames']}  (0x251-0x257)",
            f"  leader  joints alive  = {r['leader_joints_alive']}"
            f"   age={r['leader_joints_age_ms']:.0f}ms",
            f"  leader  gripper age   = {r['leader_gripper_age_ms']:.0f}ms (0x159)",
            f"  follower joints alive = {r['follower_joints_alive']}"
            f"   age={r['follower_joints_age_ms']:.0f}ms",
        ]
        if r["frames"] == 0:
            lines.append("  ⚠️ 0 帧 — CanStreamer 可能没 start 或 bus 断开")
        elif not r["leader_joints_alive"]:
            lines.append("  ⚠️ leader joints silent — 检查示教器")
        elif not r["follower_joints_alive"]:
            lines.append("  ⚠️ follower joints silent — 检查 follower 上电")
        else:
            lines.append("  ✅ healthy")
        self.can_log.appendPlainText("\n".join(lines))

    def _on_can_error(self, msg: str):
        self.can_log.appendPlainText(f"\n❌ error: {msg}")
        self.can_status.setText(f"Error: {msg}")
        self.can_status.setStyleSheet("color: #f48771; font-weight: bold;")

    def _cleanup_can(self, *args):
        self.btn_can_start.setEnabled(True)
        self._stop_can_worker()

    def _stop_can_worker(self):
        if self._can_worker is not None:
            self._can_worker.stop()
        if self._can_thread is not None:
            self._can_thread.quit()
            self._can_thread.wait(2000)
        self._can_thread = None
        self._can_worker = None

    def _copy_can_log(self):
        QGuiApplication.clipboard().setText(self.can_log.toPlainText())

    # ---- M/S sync ----

    def _start_ms_check(self):
        if self._ms_thread is not None:
            return
        if not self.hw.is_connected():
            QMessageBox.warning(
                self, "Hardware not connected",
                "请先去 采集 tab 等待 / 触发硬件连接(或点击 Reconnect Hardware)。\n"
                "Diagnostic 复用同一个 CAN bus,不会另起一条连接."
            )
            return
        self.ms_log.clear()
        self.ms_progress.setValue(0)
        self.ms_status.setText("Running ... 0.0s / 15.0s")
        self.ms_status.setStyleSheet("color: #d7ba7d; font-weight: bold;")
        self.btn_ms_start.setEnabled(False)

        self._ms_thread = QThread(self)
        self._ms_worker = MSWorker(self.hw, duration_s=15.0)
        self._ms_worker.moveToThread(self._ms_thread)
        self._ms_thread.started.connect(self._ms_worker.run)
        self._ms_worker.progress.connect(self._on_ms_progress)
        self._ms_worker.line.connect(self._on_ms_line)
        self._ms_worker.finished.connect(self._on_ms_finished)
        self._ms_worker.error.connect(self._on_ms_error)
        self._ms_worker.finished.connect(self._cleanup_ms)
        self._ms_worker.error.connect(self._cleanup_ms)
        self._ms_thread.start()

    def _on_ms_progress(self, elapsed_ms: int, total_ms: int):
        pct = int(elapsed_ms * 100 / max(1, total_ms))
        self.ms_progress.setValue(min(100, pct))
        self.ms_status.setText(
            f"Running ... {elapsed_ms/1000:.1f}s / {total_ms/1000:.1f}s"
        )

    def _on_ms_line(self, line: str):
        self.ms_log.appendPlainText(line)

    def _on_ms_finished(self, r: dict):
        self.ms_progress.setValue(100)
        max_diffs = r["max_diffs"]
        self.ms_status.setText(
            f"Done. samples={r['samples']}  max |L-F| = {max(max_diffs):.1f} deg"
        )
        self.ms_status.setStyleSheet("color: #4ec9b0; font-weight: bold;")
        self.ms_log.appendPlainText("\n=== M/S sync done ===")
        self.ms_log.appendPlainText(f"  samples = {r['samples']}")
        for i, d in enumerate(max_diffs):
            warn = "  ⚠️" if d > 5 else ""
            self.ms_log.appendPlainText(f"  J{i+1} max |L-F| = {d:5.1f} deg{warn}")
        if max(max_diffs) < 5:
            self.ms_log.appendPlainText("  ✅ tight sync")
        elif max(max_diffs) < 15:
            self.ms_log.appendPlainText("  ⚠️ moderate lag — 检查 0x470 linkage_config")
        else:
            self.ms_log.appendPlainText("  ❌ poor sync — follower 可能未跟随")

    def _on_ms_error(self, msg: str):
        self.ms_log.appendPlainText(f"\n❌ error: {msg}")
        self.ms_status.setText(f"Error: {msg}")
        self.ms_status.setStyleSheet("color: #f48771; font-weight: bold;")

    def _cleanup_ms(self, *args):
        self.btn_ms_start.setEnabled(True)
        self._stop_ms_worker()

    def _stop_ms_worker(self):
        if self._ms_worker is not None:
            self._ms_worker.stop()
        if self._ms_thread is not None:
            self._ms_thread.quit()
            self._ms_thread.wait(2000)
        self._ms_thread = None
        self._ms_worker = None

    # ---- USB devices ----

    def _refresh_usb(self):
        self.usb_list.clear()
        self.usb_list.addItem("(querying ...)")
        QGuiApplication.processEvents()
        lines = _list_usb_devices()
        self.usb_list.clear()
        for ln in lines:
            self.usb_list.addItem(ln)
