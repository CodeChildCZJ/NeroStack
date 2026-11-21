"""Tools 模块容器:5 子 tab (Settings, Cam Calib, Diagnostic, Maintenance, Exporter)."""
from typing import Optional

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTabWidget

from nero_data_ui.app.i18n import tr
from nero_data_ui.controllers.hardware_manager import HardwareManager
from nero_data_ui.controllers.recorder_controller import RecorderController
from nero_data_ui.modules.tools.cam_calib import CamCalibTab
from nero_data_ui.modules.tools.diagnostic import DiagnosticTab
from nero_data_ui.modules.tools.settings import SettingsTab
from nero_data_ui.modules.tools.exporter import ExporterTab
from nero_data_ui.modules.tools.maintenance import MaintenanceTab
from nero_data_ui.modules.tools.help import HelpTab


class ToolsModule(QWidget):
    def __init__(self, hw: HardwareManager, recorder: Optional[RecorderController] = None):
        super().__init__()
        self.hw = hw
        self.recorder = recorder
        self.tabs = QTabWidget()
        self.cam_calib = CamCalibTab()
        self.diagnostic = DiagnosticTab(hw)
        # A4: SettingsTab 接 recorder 引用,用来在 fps SpinBox 上根据 _recorder
        # 是否已建决定 enabled 状态。recorder 可能为 None(测试 / 历史调用)。
        self.settings = SettingsTab(recorder)
        self.exporter = ExporterTab()
        # Help tab — 内嵌中文用户手册,纯展示无副作用,任何调用方都可挂
        self.help_tab = HelpTab()
        # A2: Maintenance tab(只有 recorder 可用时才挂)— 单元测试 / 旧调用方
        # 可能不传 recorder,降级跳过这个 tab
        self.maintenance: Optional[MaintenanceTab] = None
        if recorder is not None:
            self.maintenance = MaintenanceTab(recorder)
        self.tabs.addTab(self.settings, tr("tab.settings", "Settings"))
        self.tabs.addTab(self.cam_calib, tr("tab.cam_calib", "Cam Calib"))
        self.tabs.addTab(self.diagnostic, tr("tab.diagnostic", "Diagnostic"))
        if self.maintenance is not None:
            self.tabs.addTab(self.maintenance, tr("tab.maintenance", "Maintenance"))
        self.tabs.addTab(self.exporter, tr("tab.exporter", "Exporter"))
        # Help tab 放最后,用户找文档时往最右翻
        self.tabs.addTab(self.help_tab, tr("tab.help", "Help"))
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self._current_tab_widget = None
        # 默认第 0 个 tab = Settings(不会触发 cam 扫描)
        self.tabs.setCurrentIndex(0)

    def _children_with_lifecycle(self):
        kids = [self.settings, self.cam_calib, self.diagnostic, self.exporter, self.help_tab]
        if self.maintenance is not None:
            kids.append(self.maintenance)
        return kids

    def _on_tab_changed(self, idx: int):
        # 离开旧 tab
        old = self._current_tab_widget
        if old is not None and hasattr(old, "on_leave"):
            try:
                old.on_leave()
            except Exception as e:
                print(f"[tools tab on_leave] {e!r}")
        # 进新 tab
        new = self.tabs.widget(idx)
        self._current_tab_widget = new
        if new is not None and hasattr(new, "on_enter"):
            try:
                new.on_enter()
            except Exception as e:
                print(f"[tools tab on_enter] {e!r}")

    def on_enter(self):
        # 模块刚被激活 → 触发当前 tab 的 on_enter
        cur = self.tabs.currentWidget()
        self._current_tab_widget = cur
        if cur is not None and hasattr(cur, "on_enter"):
            cur.on_enter()

    def on_leave(self):
        # 模块切走 → 通知当前 tab on_leave
        cur = self._current_tab_widget
        if cur is not None and hasattr(cur, "on_leave"):
            try:
                cur.on_leave()
            except Exception as e:
                print(f"[tools mod on_leave] {e!r}")
        self._current_tab_widget = None
