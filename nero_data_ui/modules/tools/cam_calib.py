"""Cam Calibration tab — 扫 cv2 cam idx + 标记 wrist/high + 保存 mapping."""
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QGroupBox,
    QGridLayout, QMessageBox,
)

from nero_data_ui.app.state import get_app_state
from nero_data_ui.app.paths import CAM_MAPPING_FILE
from nero_data_ui.widgets.camera_view import CameraView


DEFAULT_MAPPING_FILE = CAM_MAPPING_FILE


def _probe_idx(idx: int, warmup: int = 5) -> Optional[np.ndarray]:
    """打开 cam idx,预热若干帧后返回一帧 BGR;失败返回 None.

    与 setup_cam_mapping.grab_one 一致.
    """
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        return None
    for _ in range(warmup):
        cap.grab()
        cap.retrieve()
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


class _ScanThread(QThread):
    """后台扫 0..max_idx-1 的所有 cv2 cam,每发现一个 emit (idx, ndarray).

    主线程不被 cv2.VideoCapture 开/关的 ~2s/cam 阻塞;UI 全程响应。
    Qt 对 numpy ndarray 跨线程 emit 是 OK 的(object 类型自动 marshal)。
    """
    cam_found = pyqtSignal(int, object)  # (idx, BGR ndarray)

    def __init__(self, max_idx: int, parent=None):
        super().__init__(parent)
        self.max_idx = int(max_idx)

    def run(self):
        for idx in range(self.max_idx):
            try:
                frame = _probe_idx(idx)
            except Exception as e:
                print(f"[_ScanThread idx={idx}] {e!r}")
                continue
            if frame is None:
                continue
            # 跨线程 emit — Qt::QueuedConnection 自动复制 ndarray 引用
            self.cam_found.emit(idx, frame)


class _CamSlot(QWidget):
    """单个 cam 的卡片:预览 + 设备名 + 标记 + 3 按钮."""

    def __init__(self, idx: int, on_label, on_unlabel, dev_info=None):
        super().__init__()
        self.idx = idx
        self.dev_info = dev_info
        self._on_label = on_label
        self._on_unlabel = on_unlabel
        self.cap: Optional[cv2.VideoCapture] = None
        self.view = CameraView(title=f"cam[{idx}]")
        self.view.setMinimumSize(220, 165)
        self.label_status = QLabel("当前: -")
        self.label_status.setStyleSheet("font-family: Consolas, monospace;")

        self.btn_w = QPushButton("W (腕部)")
        self.btn_h = QPushButton("H (固定)")
        self.btn_clear = QPushButton("清除")
        for b in (self.btn_w, self.btn_h, self.btn_clear):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_w.setToolTip("标记为 wrist (腕部相机)")
        self.btn_h.setToolTip("标记为 high (高位固定相机)")
        self.btn_clear.setToolTip("取消该 cam 标记")
        self.btn_w.clicked.connect(lambda: self._on_label("cam_wrist", self.idx))
        self.btn_h.clicked.connect(lambda: self._on_label("cam_high", self.idx))
        self.btn_clear.clicked.connect(lambda: self._on_unlabel(self.idx))

        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_w)
        btn_row.addWidget(self.btn_h)
        btn_row.addWidget(self.btn_clear)

        layout = QVBoxLayout(self)
        if dev_info is not None:
            if dev_info.is_orbbec:
                tag = f" [Orbbec, SN={dev_info.serial}]" if dev_info.serial else " [Orbbec]"
            elif dev_info.is_builtin:
                tag = " [⚠ 笔记本自带-勿选]"
            else:
                tag = ""
            title_txt = f"cam[{idx}] · {dev_info.name}{tag}"
        else:
            title_txt = f"cam[{idx}]"
        title = QLabel(title_txt)
        title.setWordWrap(True)
        if dev_info is not None and dev_info.is_builtin:
            title.setStyleSheet("font-weight: bold; color: #f85149;")
        else:
            title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title)
        layout.addWidget(self.view)
        layout.addWidget(self.label_status)
        layout.addLayout(btn_row)

    def set_mapping_label(self, role: Optional[str]):
        """role: 'W'/'H'/None."""
        if role == "W":
            self.label_status.setText("当前: W (wrist)")
            self.label_status.setStyleSheet(
                "font-family: Consolas, monospace; color: #4ec9b0; font-weight: bold;"
            )
        elif role == "H":
            self.label_status.setText("当前: H (high)")
            self.label_status.setStyleSheet(
                "font-family: Consolas, monospace; color: #4fc1ff; font-weight: bold;"
            )
        else:
            self.label_status.setText("当前: -")
            self.label_status.setStyleSheet("font-family: Consolas, monospace;")

    def start_preview(self):
        if self.cap is not None:
            return
        cap = cv2.VideoCapture(self.idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            return
        # 预热
        for _ in range(3):
            cap.grab()
        self.cap = cap

    def tick(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            self.view.update_frame(frame)

    def stop_preview(self):
        if self.cap is None:
            # 即使 cap 已 None(没在跑),也要清画面 — 比如刚扫到 cam 但还没 start 就被 stop,
            # 或者 _on_done_reconnect 重复点。
            try:
                self.view.clear_preview(f"[cam {self.idx}] 预览已停止")
            except Exception:
                pass
            return
        try:
            self.cap.release()
        except Exception:
            pass
        self.cap = None
        # 清 QPixmap + 写提示文字,否则窗口仍显示最后一帧静态图,
        # 用户看着以为还在跑(切走 tab / 点 "标定完成 (重连硬件)" 都会触发本方法)。
        try:
            self.view.clear_preview(f"[cam {self.idx}] 预览已停止")
        except Exception:
            pass


class CamCalibTab(QWidget):
    """相机标定 tab — 扫 0..max_idx 显示能开的 cam.

    与全局 cam_mapping 同步;Save 写入 cam_mapping.json + emit AppState.cam_mapping_changed.
    """

    MAX_IDX = 5
    PREVIEW_FPS = 5  # 标定不需要 30,避免抢 cam 资源

    # P2: 用户点 "🔌 标定完成 (重连硬件)" 按钮 → 让 main_window 走 _hw_action('connect')
    request_hw_connect = pyqtSignal()

    def __init__(self, mapping_file: Optional[Path] = None):
        super().__init__()
        self.state = get_app_state()
        self.mapping_file = Path(mapping_file) if mapping_file else DEFAULT_MAPPING_FILE
        # 当前编辑中的 mapping(未 Save 前不写文件 / AppState)
        self.mapping: dict = dict(self.state.cam_mapping)

        # 顶栏
        # S6: rescan 会 open/release 全部 cam idx,与 HardwareManager 持有的
        # CamStreamer 在 Windows DSHOW 下独占冲突。改为 banner 警告 + 手动 rescan
        # (老代码 on_enter 自动 _rescan,切到此 tab 直接抢相机)。
        self.banner = QLabel(
            "⚠ 标定流程:Windows DSHOW 下相机是独占的,本 tab 与采集模块不能同时持有同一相机。\n"
            "  正确步骤:① 先到左下角点 [⏏ 断开] 释放采集模块占的相机\n"
            "         ② 回到本 tab 点 [🔄 Re-scan] 扫描 + 标记 W/H + 保存\n"
            "         ③ 切回采集模块前,左下角点 [🔌 连接] 重新连接硬件\n"
            "  若不先断开,本 tab Re-scan 会抢走采集模块的相机,导致回采集模块后画面卡死。"
        )
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet(
            "background: #5a4500; color: #ffd54f; padding: 6px;"
            "border: 1px solid #8a6d00; border-radius: 3px;"
        )

        self.detected_label = QLabel("Detected: (not scanned)")
        self.btn_scan = QPushButton("🔄 Re-scan")
        self.btn_scan.clicked.connect(self._rescan)
        top = QHBoxLayout()
        top.addWidget(self.detected_label, 1)
        top.addWidget(self.btn_scan)

        # cam 卡片栅格(动态填充)
        self.slots: dict[int, _CamSlot] = {}
        self.cards_group = QGroupBox("Cameras")
        self.cards_layout = QHBoxLayout()
        self.cards_layout.setSpacing(8)
        self.cards_group.setLayout(self.cards_layout)

        # 底部 mapping 状态
        self.mapping_label = QLabel("Current mapping: -")
        self.file_label = QLabel(f"Saved file: {self.mapping_file}")
        self.file_label.setStyleSheet("color: #888;")
        btn_save = QPushButton("💾 保存映射")
        btn_reset = QPushButton("↩ 撤销修改")
        # P2: 用户标定完想回采集模块需绕一圈点左下角 [🔌 连接],这里加快捷按钮:
        # 先 stop 所有 cam 预览(必须先 release 才能让 HardwareManager 重连),
        # 然后 emit request_hw_connect → main_window._hw_action('connect') 异步连。
        self.btn_done_reconnect = QPushButton("🔌 标定完成 (重连硬件)")
        self.btn_done_reconnect.setStyleSheet(
            "background: #2d5a2d; color: #c8f0c8; padding: 6px 12px; font-weight: bold;"
        )
        self.btn_done_reconnect.setToolTip(
            "释放本 tab 占用的相机 + 发送给 main_window 走异步硬件重连;\n"
            "之后切回采集模块即可看到 wrist/high 画面。"
        )
        btn_save.clicked.connect(self._save)
        btn_reset.clicked.connect(self._reset_to_saved)
        self.btn_done_reconnect.clicked.connect(self._on_done_reconnect)

        bottom_row = QHBoxLayout()
        bottom_row.addWidget(btn_save)
        bottom_row.addWidget(btn_reset)
        bottom_row.addStretch(1)
        bottom_row.addWidget(self.btn_done_reconnect)

        hint_label = QLabel(
            "说明:点 W 把这个 cam index 标为腕部,H 标为高位第三视角。"
            "保存后下次启动 UI / collect.py 会自动读这个映射。"
        )
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color: #888;")

        layout = QVBoxLayout(self)
        layout.addWidget(self.banner)
        layout.addLayout(top)
        layout.addWidget(self.cards_group, 1)
        layout.addWidget(self.mapping_label)
        layout.addWidget(self.file_label)
        layout.addWidget(hint_label)
        layout.addLayout(bottom_row)

        # 每 cam 共享一个 QTimer
        self.timer = QTimer(self)
        self.timer.setInterval(int(1000 / self.PREVIEW_FPS))
        self.timer.timeout.connect(self._tick_all)

        self._scanned_once = False
        # P1: 异步扫描线程引用(防止并发触发 / 提前 GC)
        self._scan_thread: Optional[_ScanThread] = None

    # ---- 生命周期 ----

    def on_enter(self):
        # S6: 不再 on_enter 自动 _rescan,改为手动 [Re-scan] 触发,避免与
        # HardwareManager 抢相机。已扫过的 slot 也不会自动 start_preview。
        if self._scanned_once:
            for s in self.slots.values():
                s.start_preview()
            self.timer.start()

    def on_leave(self):
        self.timer.stop()
        for s in self.slots.values():
            s.stop_preview()
        # P1: 切走时若扫描线程还在跑,等它跑完(单次 ≤ 10s)— 否则下个 tab
        # 可能抢同一 cam idx,scan thread 还在 cv2.VideoCapture.open。
        # 通常用户不会扫到一半就切;但保险起见 wait,且 wait 期间 processEvents
        # 让 UI 不假死。
        if self._scan_thread is not None and self._scan_thread.isRunning():
            from PyQt6.QtWidgets import QApplication
            import time as _t
            deadline = _t.monotonic() + 12.0
            while self._scan_thread is not None and self._scan_thread.isRunning() and _t.monotonic() < deadline:
                QApplication.processEvents()
                _t.sleep(0.05)

    # ---- 扫描 ----

    def _rescan(self):
        """P1: 异步扫描 — 用 _ScanThread 在后台跑 5 次 _probe_idx,主线程不卡 ~10s.

        每发现一个 cam,thread 通过 cam_found signal 把 (idx, frame) 派回主线程,
        主线程创 _CamSlot 加进 layout(逐个出现,有"扫描进行中"的反馈)。
        finished → 启动 PREVIEW_FPS 共享 timer + 重新 enable Re-scan 按钮。
        """
        if self._scan_thread is not None and self._scan_thread.isRunning():
            return  # 防重复点
        # 先停所有现有预览(rescan 前后 cam idx 可能完全不同)
        self.timer.stop()
        for s in list(self.slots.values()):
            s.stop_preview()
        # 清布局
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        self.slots.clear()

        # UI 反馈:label 显"扫描中" + scan 按钮 disable + 重连按钮也禁掉(扫描中重连无意义)
        self.detected_label.setText("Detected: 扫描中 ... (后台跑,UI 可继续操作)")
        self.btn_scan.setEnabled(False)
        self.btn_done_reconnect.setEnabled(False)

        # 枚举系统视频设备名（识别 Orbbec vs 笔记本自带摄像头）
        try:
            from realstack.hw.cameras.device_info import list_video_devices
            self._dev_by_idx = {d.index: d for d in list_video_devices()}
        except Exception:
            self._dev_by_idx = {}

        # 起后台线程
        self._scan_thread = _ScanThread(self.MAX_IDX, parent=self)
        self._scan_thread.cam_found.connect(self._on_cam_found)
        self._scan_thread.finished.connect(self._on_scan_finished)
        self._scan_thread.start()

    def _on_cam_found(self, idx: int, frame):
        """主线程:扫到一个 cam → 创卡片 + 显示首帧."""
        dev_info = getattr(self, "_dev_by_idx", {}).get(idx)
        slot = _CamSlot(idx, on_label=self._on_label, on_unlabel=self._on_unlabel, dev_info=dev_info)
        try:
            slot.view.update_frame(frame)
        except Exception as e:
            print(f"[_on_cam_found idx={idx} update_frame] {e!r}")
        self.slots[idx] = slot
        # 插在 stretch 之前 — 用 count() 当前位置(本函数运行时 layout 还没塞 stretch)
        self.cards_layout.addWidget(slot)
        # 即时刷一次状态 label / mapping 着色 — 让用户看到"已发现 N 个"
        detected = sorted(self.slots.keys())
        self.detected_label.setText(
            f"Detected: {', '.join(str(i) for i in detected)}  ({len(detected)} cams,扫描中 ...)"
        )
        self._refresh_labels()

    def _on_scan_finished(self):
        """扫描线程跑完 → 启动共享 timer + 重新 enable 按钮 + 释放 thread."""
        # 加 stretch 让卡片左对齐
        self.cards_layout.addStretch(1)

        detected = sorted(self.slots.keys())
        if detected:
            self.detected_label.setText(
                f"Detected: {', '.join(str(i) for i in detected)}  ({len(detected)} cams)"
            )
        else:
            self.detected_label.setText("Detected: (no cameras)")

        self._scanned_once = True
        self._refresh_labels()
        # 启动预览
        for s in self.slots.values():
            s.start_preview()
        self.timer.start()

        # enable 按钮
        self.btn_scan.setEnabled(True)
        self.btn_done_reconnect.setEnabled(True)

        # 释放 thread
        if self._scan_thread is not None:
            self._scan_thread.deleteLater()
            self._scan_thread = None

    def _tick_all(self):
        for s in self.slots.values():
            s.tick()

    # ---- mapping ----

    def _on_label(self, role: str, idx: int):
        dev_info = getattr(self, "_dev_by_idx", {}).get(idx)
        if dev_info is not None and dev_info.is_builtin:
            ans = QMessageBox.warning(
                self, "检测到笔记本内置摄像头",
                f"cam[{idx}] 是笔记本自带摄像头（{dev_info.name}），通常不应作为机器人视角。\n\n"
                "确定仍要绑定它吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        # 同一 cam 之前是别的 role → 清旧
        for r in ("cam_wrist", "cam_high"):
            if r != role and self.mapping.get(r) == idx:
                self.mapping.pop(r, None)
        self.mapping[role] = idx
        self._refresh_labels()

    def _on_unlabel(self, idx: int):
        for r in ("cam_wrist", "cam_high"):
            if self.mapping.get(r) == idx:
                self.mapping.pop(r, None)
        self._refresh_labels()

    def _refresh_labels(self):
        # 卡片上标签
        for idx, slot in self.slots.items():
            role = None
            if self.mapping.get("cam_wrist") == idx:
                role = "W"
            elif self.mapping.get("cam_high") == idx:
                role = "H"
            slot.set_mapping_label(role)
        # 底部 summary
        w = self.mapping.get("cam_wrist", "-")
        h = self.mapping.get("cam_high", "-")
        self.mapping_label.setText(f"Current mapping: wrist={w}  high={h}")

    def _save(self):
        try:
            from realstack.apps.cam_map import write_cam_mapping
            devs = list(getattr(self, "_dev_by_idx", {}).values()) or None
            write_cam_mapping(self.mapping_file, self.mapping, devices=devs)
        except Exception as e:
            QMessageBox.warning(self, "保存失败", repr(e))
            return
        self.state.set_cam_mapping(self.mapping)
        self.state.save()
        QMessageBox.information(
            self, "已保存",
            f"相机映射（含硬件序列号，支持后续自适应找相机）已写入:\n{self.mapping_file}\n\n"
            f"点「标定完成 (重连硬件)」即可立刻生效。"
        )

    def _reset_to_saved(self):
        if self.mapping_file.exists():
            try:
                # utf-8-sig: 容忍 BOM(用户可能手动编辑过这个文件)
                with open(self.mapping_file, encoding="utf-8-sig") as f:
                    self.mapping = json.load(f)
            except Exception as e:
                QMessageBox.warning(self, "读取失败", repr(e))
                self.mapping = dict(self.state.cam_mapping)
        else:
            self.mapping = dict(self.state.cam_mapping)
        self._refresh_labels()

    # ---- P2: 一键重连硬件 ----
    def _on_done_reconnect(self):
        """点 "🔌 标定完成 (重连硬件)" → 释放本 tab 占用的所有 cam,emit signal 让
        main_window 走异步 _hw_action('connect'). 不直接持有 main_window 引用,
        通过 pyqtSignal 解耦(同 CaptureModule.request_connect 一样 wiring)."""
        # 1) 必须先释放本 tab 抓着的 cam,否则 HardwareManager.connect 会撞 DSHOW 独占
        self.timer.stop()
        for s in list(self.slots.values()):
            s.stop_preview()
        # 2) 扫描线程若还在跑也要等(冲突同上)
        if self._scan_thread is not None and self._scan_thread.isRunning():
            from PyQt6.QtWidgets import QApplication
            import time as _t
            deadline = _t.monotonic() + 12.0
            while self._scan_thread is not None and self._scan_thread.isRunning() and _t.monotonic() < deadline:
                QApplication.processEvents()
                _t.sleep(0.05)
        # 3) emit — main_window 会接到走 _hw_action('connect')
        self.request_hw_connect.emit()
