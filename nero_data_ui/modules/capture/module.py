# nero_data_ui/modules/capture/module.py
"""Capture 模块容器:2 子 tab (Live View, Health)."""
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTabWidget
from nero_data_ui.app.i18n import tr
from nero_data_ui.controllers.hardware_manager import HardwareManager
from nero_data_ui.controllers.recorder_controller import RecorderController
from nero_data_ui.modules.capture.live_view import LiveViewTab
from nero_data_ui.modules.capture.health import HealthTab


class CaptureModule(QWidget):
    # P1-1: on_enter 时若 hw 未连接,emit 这个 signal 让 main_window 走异步
    # _hw_action('connect'),避免在主线程同步阻塞 ~2s(USB cam 预热 + CAN 初始化)。
    request_connect = pyqtSignal()

    def __init__(self, hw: HardwareManager, recorder: RecorderController):
        super().__init__()
        self.hw = hw
        self.recorder = recorder
        self.tabs = QTabWidget()
        self.live_view = LiveViewTab(hw, recorder)
        self.health = HealthTab(hw)
        self.tabs.addTab(self.live_view, tr("tab.live_view", "Live View"))
        self.tabs.addTab(self.health, tr("tab.health", "Health"))
        # S5: 子 tab 切换时也派发 on_enter/on_leave,Health 离开时 1Hz timer 停掉。
        self.tabs.currentChanged.connect(self._on_subtab_changed)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        # 当前激活 tab(默认 0:实时预览),用于 on_enter/on_leave 时只调当前 tab
        self._active_subtab_idx = 0

    def _subtab_at(self, idx: int):
        w = self.tabs.widget(idx)
        return w

    def _on_subtab_changed(self, idx: int):
        # 子 tab 切换:旧 leave / 新 enter — 只在父模块已"on_enter" 时才转发
        # (避免初始构造时空 enter / 整个 Capture 已 on_leave 后子 tab 又被点)
        old = self._subtab_at(self._active_subtab_idx)
        new = self._subtab_at(idx)
        if old is not None and hasattr(old, "on_leave"):
            try:
                old.on_leave()
            except Exception as e:
                print(f"[CaptureModule subtab leave] {e!r}")
        if new is not None and hasattr(new, "on_enter"):
            try:
                new.on_enter()
            except Exception as e:
                print(f"[CaptureModule subtab enter] {e!r}")
        self._active_subtab_idx = idx

    def on_enter(self):
        """切到此模块时:启动当前子 tab。

        不自动连硬件 — 用户按左下角"🔌 连接"按钮才连(避免 SDK 崩拖垮 UI)。
        LiveView.start() 总会调 — UI tick timer 跟 hw 状态独立,未连接时
        _tick 按 hw.is_connected() 早退,不会崩,只是画面是 "no frame yet"。
        """
        self.live_view.start()
        # S5: 当前激活子 tab 也启动(默认 LiveView,但若用户切到 Health 后又切回
        # Capture,需要让 Health timer 重新启动)
        cur = self._subtab_at(self._active_subtab_idx)
        if cur is not None and cur is not self.live_view and hasattr(cur, "on_enter"):
            try:
                cur.on_enter()
            except Exception as e:
                print(f"[CaptureModule on_enter subtab] {e!r}")

    def on_leave(self):
        """切走时:停 LiveView tick + 把停 timer 等任务派发给所有有 on_leave 的子 tab."""
        self.live_view.stop()
        # S5: HealthTab 1Hz timer 必须停,否则切走仍在抓 hw.can.health() 等。
        for i in range(self.tabs.count()):
            w = self.tabs.widget(i)
            if w is self.live_view:
                continue   # LiveView 用 start/stop 自己管理
            if hasattr(w, "on_leave"):
                try:
                    w.on_leave()
                except Exception as e:
                    print(f"[CaptureModule on_leave subtab] {e!r}")
