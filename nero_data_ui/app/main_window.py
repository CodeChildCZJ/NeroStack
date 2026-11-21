# nero_data_ui/app/main_window.py
"""MainWindow:侧边栏 + StackedWidget + StatusBar."""
import json
import sys
from pathlib import Path
from typing import Optional
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QSplitter,
    QListWidget, QListWidgetItem, QStackedWidget, QLabel, QStatusBar,
    QPushButton, QApplication,
)
from nero_data_ui.app.state import get_app_state
from nero_data_ui.app.theme import apply_theme, COLORS
from nero_data_ui.app import i18n
from nero_data_ui.app.i18n import tr
from nero_data_ui.app.paths import CAM_MAPPING_FILE
from nero_data_ui.controllers.hardware_manager import HardwareManager
from nero_data_ui.controllers.recorder_controller import RecorderController, RecState
from nero_data_ui.controllers.backend_select import hardware_manager_cls, recorder_controller_cls
from nero_data_ui.modules.capture.module import CaptureModule


# ──────────────────────────────────────────────────────────────────────────
# B1: HardwareManager.connect/disconnect/reconnect 都是同步阻塞调用
# (cam 预热 30 帧 ≈ 1s + CAN bus 初始化),直接在主线程调会卡 UI 几秒。
# 用 QThread 包,跑期间所有按钮 disable,finished signal 重新 enable。
# ──────────────────────────────────────────────────────────────────────────
class _HwConnectThread(QThread):
    """异步跑 hw.connect()/disconnect()/reconnect(),不卡 UI."""
    finished_ok = pyqtSignal(str, bool)   # action, success
    finished_err = pyqtSignal(str, str)   # action, repr(err)

    def __init__(self, hw: HardwareManager, action: str, parent=None):
        super().__init__(parent)
        self.hw = hw
        self.action = action   # 'connect' / 'disconnect' / 'reconnect'

    def run(self):
        try:
            if self.action == "connect":
                ok = bool(self.hw.connect())
            elif self.action == "disconnect":
                self.hw.disconnect()
                ok = True
            elif self.action == "reconnect":
                ok = bool(self.hw.reconnect())
            else:
                self.finished_err.emit(self.action, f"unknown action {self.action!r}")
                return
            self.finished_ok.emit(self.action, ok)
        except Exception as e:
            self.finished_err.emit(self.action, repr(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.state = get_app_state()
        # i18n 早 bind:get_app_state().load() 已把 config.json 的 language 字段读进来
        # 这里把它推给 i18n 模块,所有 tr() 调用都按当前语言查表
        i18n.set_language(self.state.language)
        self.setWindowTitle(tr("window.title", "NERO Data Collector"))
        self.resize(1400, 900)

        apply_theme(QApplication.instance(), self.state.theme)

        # 同步外部 cam_mapping.json 到 AppState(若用户跑过 setup_cam_mapping.py)
        _cam_mapping_file = CAM_MAPPING_FILE
        if _cam_mapping_file.exists():
            try:
                # utf-8-sig: 容忍用户用 Notepad / PowerShell 写入的 BOM
                with open(_cam_mapping_file, encoding="utf-8-sig") as f:
                    ext = json.load(f)
                if ext != self.state.cam_mapping:
                    self.state.set_cam_mapping(ext)
                    self.state.save()
            except Exception as e:
                print(f"[cam_mapping load] {e!r}")

        # HardwareManager 单例(全 UI 共享)
        self.hw = hardware_manager_cls()(
            can_channel=self.state.can_channel,
            cam_wrist_idx=self.state.cam_mapping.get("cam_wrist", 1),
            cam_high_idx=self.state.cam_mapping.get("cam_high", 0),
            **self._realstack_hw_kwargs(),
        )

        # 2026-11-10 czj 定: software_teleop 采集写单独目录 (不和旧固件联动采的 dataset 混写)
        if self._is_software_teleop():
            self._drop_mismatched_software_dataset()
            sw = self.state.activate_software_teleop_dataset(self._default_software_dataset_dir())
            if sw is not None and self.state.dataset_dir_software_teleop is None:
                sw.mkdir(parents=True, exist_ok=True)   # 默认目录首次: 建空目录 (写盘器认空目录 = 新建)
            print(f"[main_window] software_teleop 数据集目录 = {sw}")

        # P0: 容错 dataset_dir 不存在
        # 用户改/删/移动 dataset 目录后,config.json 旧路径会让 LeRobot resume 崩
        # (resume existing dataset → LeRobot 找不到 meta/info.json → 抛错 → UI 启动失败)
        # 检测不存在 → 静默置 None,LiveView 第一次 SPACE 会重新弹对话框选目录
        if self.state.dataset_dir is not None and not self.state.dataset_dir.exists():
            print(f"[main_window] dataset_dir 不存在: {self.state.dataset_dir},已重置,请下次录制时重新选择")
            self.state.set_dataset(None, notify=False)
            self.state.save()

        # RecorderController 单例(全 UI 共享)
        # S4: dataset_dir 允许 None — 用户第一次按 SPACE 时 LiveView._ensure_session_chosen
        # 会弹对话框让选;_ensure_recorder 内已对 None 抛错兜底。
        # 老代码塞 _placeholder_ds(_unused_session_<ts>) 会污染 G:/VLA/data 顶层 + 引混淆。
        self.recorder = recorder_controller_cls()(
            hw=self.hw,
            dataset_dir=self.state.dataset_dir,
            task=self.state.task or "untitled",
            fps=self.state.fps_default,
        )

        # 本次会话存了几条 (关窗时据此决定要不要问 finalize stats.json)
        self._session_saved_eps = 0

        def _count_saved(*_a):
            self._session_saved_eps += 1
        self.recorder.episode_saved.connect(_count_saved)

        # Settings tab 修改 task / dataset 时,实时同步到 RecorderController(IDLE 才接受)
        self.state.dataset_changed.connect(self._on_state_dataset_changed)
        self.state.task_changed.connect(self._on_state_task_changed)
        # Settings Apply 后 emit config_changed → 推 fps 等可热更新字段
        self.state.config_changed.connect(self._on_state_config_changed)
        # B8: recorder 因 LeRobot resume 失败 fallback 到新时间戳目录,持久化 + 告知用户
        self.recorder.dataset_fallback.connect(self._on_recorder_dataset_fallback)

        # ── 主分割 ─────────────────────────────────
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # 左:侧边栏(QListWidget + 底部硬件状态)
        sidebar = QWidget()
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(0, 0, 0, 0)

        self.sidebar_list = QListWidget()
        self.sidebar_list.setFixedWidth(180)
        for key, default in (
            ("module.capture", "Capture"),
            ("module.dataset", "Dataset"),
            ("module.tools", "Tools"),
        ):
            QListWidgetItem(tr(key, default), self.sidebar_list)
        self.sidebar_list.setCurrentRow(0)
        self.sidebar_list.currentRowChanged.connect(self._on_sidebar_changed)

        # 底部硬件状态区 (B1: 真实化)
        # 状态 label + 3 按钮:连接 / 重连 / 断开
        self.hw_status_label = QLabel()
        self.hw_status_label.setTextFormat(Qt.TextFormat.RichText)
        self.hw_err_label = QLabel("")
        self.hw_err_label.setStyleSheet("color: #888; font-size: 10px;")
        self.hw_err_label.setWordWrap(True)

        hw_btn_row = QHBoxLayout()
        hw_btn_row.setContentsMargins(0, 0, 0, 0)
        self.hw_connect_btn = QPushButton(tr("hw.connect", "🔌 Connect"))
        self.hw_reconnect_btn = QPushButton(tr("hw.reconnect", "🔁 Reconnect"))
        self.hw_disconnect_btn = QPushButton(tr("hw.disconnect", "⏏ Disconnect"))
        for b in (self.hw_connect_btn, self.hw_reconnect_btn, self.hw_disconnect_btn):
            b.setMinimumHeight(24)
            hw_btn_row.addWidget(b)
        self.hw_connect_btn.clicked.connect(lambda: self._hw_action("connect"))
        self.hw_reconnect_btn.clicked.connect(lambda: self._hw_action("reconnect"))
        self.hw_disconnect_btn.clicked.connect(lambda: self._hw_action("disconnect"))

        # 跟踪进行中的 hw 操作线程 (QThread)
        self._hw_thread: _HwConnectThread | None = None

        # 订阅 hw 状态变更 + 错误信号
        self.hw.state_changed.connect(self._on_hw_state_changed)
        self.hw.error_occurred.connect(self._on_hw_error_occurred)

        sb_layout.addWidget(self.sidebar_list, 1)
        sb_layout.addWidget(self.hw_status_label)
        sb_layout.addWidget(self.hw_err_label)
        sb_layout.addLayout(hw_btn_row)
        # 2026-11-10: realstack software_teleop — 从臂被使能并跟随主臂: 醒目状态 + HOLD / 恢复 / 清故障
        self._build_teleop_panel(sb_layout)

        # 立即根据当前 hw 状态刷一次按钮 + label
        self._on_hw_state_changed(self.hw._state)

        # 右:StackedWidget
        self.stack = QStackedWidget()

        # 模块 0: 采集 (真实现)
        self.capture_mod = CaptureModule(self.hw, self.recorder)
        # P1-1: CaptureModule.on_enter 不再同步 hw.connect,转 emit signal
        # 让我们走异步线程,主线程不阻塞。
        self.capture_mod.request_connect.connect(self._on_capture_request_connect)
        self.stack.addWidget(self.capture_mod)

        # 模块 1: 数据集 (真实现)
        from nero_data_ui.modules.dataset.module import DatasetModule
        self.dataset_mod = DatasetModule(recorder=self.recorder)
        self.stack.addWidget(self.dataset_mod)

        # 模块 2: 工具 (真实现)
        from nero_data_ui.modules.tools.module import ToolsModule
        self.tools_mod = ToolsModule(self.hw, self.recorder)
        self.stack.addWidget(self.tools_mod)
        # P2: CamCalib 的 "🔌 标定完成 (重连硬件)" → 走 _hw_action('connect')
        # 同 capture_mod.request_connect 一样 wiring(异步线程,不卡 UI)
        try:
            self.tools_mod.cam_calib.request_hw_connect.connect(
                self._on_cam_calib_request_connect
            )
        except Exception as e:
            print(f"[main_window cam_calib wire] {e!r}")

        splitter.addWidget(sidebar)
        splitter.addWidget(self.stack)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self.setCentralWidget(splitter)

        # ── StatusBar ───────────────────────────────
        bar = QStatusBar()
        self.setStatusBar(bar)

        # B2: 4 lamp 真实化 — 用富文本 span 染色 (emoji 在 Windows 上色彩不一致)
        # 拆成 4 个 QLabel,方便单独更新
        self.lamp_can = QLabel()
        self.lamp_wrist = QLabel()
        self.lamp_high = QLabel()
        self.lamp_ms = QLabel()
        for lbl in (self.lamp_can, self.lamp_wrist, self.lamp_high, self.lamp_ms):
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setStyleSheet("padding: 0 6px;")

        lamp_box = QWidget()
        lamp_lay = QHBoxLayout(lamp_box)
        lamp_lay.setContentsMargins(0, 0, 0, 0)
        lamp_lay.setSpacing(0)
        for lbl in (self.lamp_can, self.lamp_wrist, self.lamp_high, self.lamp_ms):
            lamp_lay.addWidget(lbl)
        lamp_lay.addStretch(1)

        # B3: Task/Dataset 真实化
        self.task_label = QLabel()
        self.task_label.setTextFormat(Qt.TextFormat.PlainText)

        self.keys_label = QLabel(tr("header.keys_hint",
                                    "[SPACE]rec [S]save [BKSP]discard [ESC]quit"))
        bar.addWidget(lamp_box, 1)
        bar.addWidget(self.task_label, 2)
        bar.addPermanentWidget(self.keys_label)

        # 初始化 lamp 显示 (未连接)
        self._refresh_lamps_disconnected()
        # M/S 高 diff 持续起始时间 (monotonic),用于判定"打滑"
        # 简化版按 plan B2 末:只看当前 diff,>5° 红;此字段保留备用
        self._ms_high_since: float = 0.0

        # 订阅 hw.health_update 更新 lamp
        self.hw.health_update.connect(self._on_health_update)
        # state 变 disconnected 时也要把 lamp 置灰
        self.hw.state_changed.connect(self._on_hw_state_changed_for_lamps)
        # C1/C2: cam 重连成功 / CAN 离线 → 状态栏短提示 (3s)
        self.hw.cam_reconnected.connect(self._on_cam_reconnected)
        self.hw.can_disconnected.connect(self._on_can_disconnected_signal)
        # P1-3: CAN 从断开自行恢复 → 状态栏 toast,提示用户可以继续录制
        self.hw.can_reconnected.connect(self._on_can_reconnected_signal)

        # B3: 订阅 task / dataset 变更 + 启动时立即刷新
        self.state.task_changed.connect(lambda _t: self._refresh_task_label())
        self.state.dataset_changed.connect(lambda _p: self._refresh_task_label())
        self._refresh_task_label()

        # 全局快捷键 — 只在 capture 模块下生效
        from PyQt6.QtGui import QShortcut, QKeySequence
        self._sc_space = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self._sc_space.activated.connect(self._on_space)
        self._sc_save = QShortcut(QKeySequence(Qt.Key.Key_S), self)
        self._sc_save.activated.connect(self._on_save_key)
        self._sc_discard = QShortcut(QKeySequence(Qt.Key.Key_Backspace), self)
        self._sc_discard.activated.connect(self._on_discard_key)
        self._sc_esc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._sc_esc.activated.connect(self.close)
        # software_teleop 干预键 (= 控制台 h / g / x); 不看当前模块 / 按钮焦点 (HOLD 任何时候都要能按)
        self._sc_hold = QShortcut(QKeySequence(Qt.Key.Key_H), self)
        self._sc_hold.activated.connect(self._on_teleop_hold)
        self._sc_resume = QShortcut(QKeySequence(Qt.Key.Key_G), self)
        self._sc_resume.activated.connect(self._on_teleop_resume)
        self._sc_clear = QShortcut(QKeySequence(Qt.Key.Key_X), self)
        self._sc_clear.activated.connect(self._on_teleop_clear)

        # 启动后 100ms 触发默认 module 的 on_enter
        # CaptureModule.on_enter 不再自动连硬件 — 用户按"🔌 连接"按钮才连。
        # 但启动后 500ms 尝试一次 auto connect:能连上就连(常见正常场景),
        # 连不上(USB-CAN 句柄残留 / 没插)就静默,状态显示"已断开",
        # UI 完全可用(浏览旧 dataset / 改 settings 等),用户自己按按钮重试。
        QTimer.singleShot(100, lambda: self._on_sidebar_changed(0))
        QTimer.singleShot(500, self._try_auto_connect)

    # ──────────────────────────────────────────────────────────────────
    # 2026-11-10: realstack software_teleop (主臂单独 USB-CAN, PC 转发, 从臂使能)
    # ──────────────────────────────────────────────────────────────────
    def _realstack_hw_kwargs(self) -> dict:
        """realstack 后端才认的构造参数 (legacy HardwareManager 不收)。"""
        from nero_data_ui.controllers import backend_select
        if backend_select.resolve_backend() != backend_select.REALSTACK:
            return {}
        return {"collect_mode": getattr(self.state, "collect_mode", None) or "software_teleop",
                "collect_profile": getattr(self.state, "collect_profile", None) or "collect_software_fast"}

    def _is_software_teleop(self) -> bool:
        return getattr(self.hw, "collect_mode", None) == "software_teleop"

    def _drop_mismatched_software_dataset(self) -> None:
        """11-11 默认改 B 格式: 上次记住的软件遥操目录若是另一种格式 (如旧 A 格式 realstack_collect_software_fast),
        不再沿用 -> 回到 profile 默认目录 (旧目录原样保留, 只是不再往里写)。"""
        sw = self.state.dataset_dir_software_teleop
        if sw is None:
            return
        try:
            from realstack.apps.collect import WRITER_FORMAT, dataset_format
            want = WRITER_FORMAT.get(str(self.hw.profile.collect.writer))
            have = dataset_format(sw)
        except Exception as e:  # noqa: BLE001
            print(f"[main_window] 核对软件遥操数据集格式失败 (沿用 {sw}): {e!r}")
            return
        if want is not None and have in ("lerobot", "agilex_raw") and have != want:
            print(f"[main_window] 软件遥操目录 {sw} 是 {have} 格式, 当前写盘格式 {want} -> 改用 profile 默认目录")
            self.state.dataset_dir_software_teleop = None

    def _default_software_dataset_dir(self) -> Optional[Path]:
        """软件遥操默认数据集目录 = 旧 dataset_dir 的同级 + profile collect.dataset_dir 的目录名
        (如 nero_data/realstack_collect_software_fast)。旧 dataset_dir 未设 → None (按 SPACE 时弹窗选);
        不落到 exe 的 _internal 下 (重打包会清空 dist)。"""
        legacy = self.state.dataset_dir
        if legacy is None:
            return None
        try:
            name = Path(self.hw.profile.collect.dataset_dir).name
        except Exception as e:  # noqa: BLE001
            print(f"[main_window] 读 profile collect.dataset_dir 失败, 用默认名: {e!r}")
            name = "realstack_collect_software"
        return Path(legacy).parent / name

    def _build_teleop_panel(self, sb_layout):
        self.teleop_box = QWidget()
        lay = QVBoxLayout(self.teleop_box)
        lay.setContentsMargins(0, 4, 0, 0)
        self.teleop_label = QLabel("")
        self.teleop_label.setTextFormat(Qt.TextFormat.RichText)
        self.teleop_label.setWordWrap(True)
        self.teleop_label.setStyleSheet("font-size: 11px;")
        self.teleop_msg_label = QLabel("")
        self.teleop_msg_label.setWordWrap(True)
        self.teleop_msg_label.setStyleSheet("color: #aaa; font-size: 10px;")
        self.teleop_hold_btn = QPushButton("⏸ HOLD 停住从臂  [H]")
        self.teleop_hold_btn.setMinimumHeight(40)
        self.teleop_hold_btn.setStyleSheet(
            "QPushButton { background: #b71c1c; color: white; font-weight: bold; font-size: 13px;"
            " border: 2px solid #ff5252; border-radius: 4px; }"
            "QPushButton:disabled { background: #3a2a2a; color: #777; border: 1px solid #555; }")
        self.teleop_hold_btn.setToolTip("安全态 HOLD (= 控制台 h): 从臂停在最后目标, 不再跟主臂。录制中会自动暂停。")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.teleop_resume_btn = QPushButton("▶ 恢复 [G]")
        self.teleop_resume_btn.setToolTip("HOLD → RUNNING (= g): 从臂经混合过渡追上主臂。先把主臂摆到从臂附近。")
        self.teleop_clear_btn = QPushButton("清故障 [X]")
        self.teleop_clear_btn.setToolTip("FAULT → HOLD (= x), 之后再按恢复。")
        row.addWidget(self.teleop_resume_btn)
        row.addWidget(self.teleop_clear_btn)
        lay.addWidget(self.teleop_label)
        lay.addWidget(self.teleop_hold_btn)
        lay.addLayout(row)
        lay.addWidget(self.teleop_msg_label)
        sb_layout.addWidget(self.teleop_box)
        self.teleop_hold_btn.clicked.connect(self._on_teleop_hold)
        self.teleop_resume_btn.clicked.connect(self._on_teleop_resume)
        self.teleop_clear_btn.clicked.connect(self._on_teleop_clear)
        self.teleop_box.setVisible(self._is_software_teleop())
        if hasattr(self.hw, "notice"):
            self.hw.notice.connect(self._on_hw_notice)
        if hasattr(self.hw, "teleop_status"):
            self.hw.teleop_status.connect(self._on_teleop_status)
        self.hw.health_update.connect(self._on_teleop_health)
        self.hw.state_changed.connect(lambda _s: self._refresh_teleop_panel())
        self._refresh_teleop_panel()

    def _on_teleop_hold(self):
        if self._is_software_teleop() and not self.hw.teleop_hold():
            self.statusBar().showMessage("HOLD 未发出: 软件遥操没在运行", 3000)

    def _on_teleop_resume(self):
        if self._is_software_teleop() and not self.hw.teleop_resume():
            self.statusBar().showMessage("恢复未发出: 软件遥操没在运行", 3000)

    def _on_teleop_clear(self):
        if self._is_software_teleop() and not self.hw.teleop_clear():
            self.statusBar().showMessage("清故障未发出: 软件遥操没在运行", 3000)

    def _on_hw_notice(self, title: str, text: str):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(self, title, text)

    def _on_teleop_status(self, text: str):
        self.teleop_msg_label.setText(text)

    def _on_teleop_health(self, h: dict):
        if self._is_software_teleop():
            self._refresh_teleop_panel(h.get("teleop"))

    def _refresh_teleop_panel(self, th: dict | None = None):
        if not self._is_software_teleop():
            return
        if th is None:
            try:
                th = self.hw.teleop_health()
            except Exception as e:  # noqa: BLE001
                print(f"[teleop_health] {e!r}")
                th = {}
        running = bool(th.get("running"))
        mode = th.get("safety_mode") or "-"
        prof = th.get("profile") or getattr(self.hw, "collect_profile", "")
        if running:
            color = {"RUNNING": COLORS["rec"], "HOLD": COLORS["warn"], "FAULT": COLORS["rec"]}.get(mode, COLORS["warn"])
            what = {"RUNNING": "从臂已使能, 正在跟随主臂运动",
                    "HOLD": "HOLD: 从臂已使能并停住 (不跟主臂)",
                    "FAULT": "FAULT: 不下发, 先清故障再恢复"}.get(mode, mode)
            hz = float(th.get("loop_hz", 0.0) or 0.0)
            self.teleop_label.setText(
                f"<span style='color:{color};font-weight:bold;'>⚠ 软件遥操 [{mode}]</span><br>"
                f"<span>{what}</span><br>"
                f"<span style='color:{COLORS['muted']};'>{prof} · 环 {hz:.0f} Hz</span>")
        else:
            self.teleop_label.setText(
                f"<span style='color:{COLORS['muted']};font-weight:bold;'>软件遥操 (未运行)</span><br>"
                f"<span style='color:{COLORS['muted']};'>连接 = 从臂使能 + 慢速对齐到主臂 ({prof})</span>")
        self.teleop_hold_btn.setEnabled(running)
        self.teleop_resume_btn.setEnabled(running and mode == "HOLD")
        self.teleop_clear_btn.setEnabled(running and mode == "FAULT")

    def _try_auto_connect(self):
        """启动时尝试连一次硬件,失败不烦用户(状态显示已断开,用户按按钮重试)。"""
        if self.hw.is_connected() or (self._hw_thread is not None and self._hw_thread.isRunning()):
            return
        if self._is_software_teleop():   # 软件遥操连接会使能从臂并移动: 必须操作员手动点 "连接"
            self.statusBar().showMessage(
                "软件遥操模式: 连接会使能从臂并慢速对齐到主臂, 把主臂摆到从臂附近后手动点 '🔌 连接'", 10000)
            return
        self._hw_action("connect", silent_on_probe_fail=True)

    def _in_capture(self) -> bool:
        return self.stack.currentIndex() == 0

    def _shortcut_blocked(self) -> bool:
        """S8: 守住全局快捷键。
        * 有 modal dialog 在 → return True(避免按 SPACE 同时关弹窗 + toggle 录制)。
        * 当前 focus 在 QPushButton 上 → return True(避免按 Space 既触发按钮又触发录制)。
          注意 Details 折叠按钮一旦点击就抢 focus,之后按 SPACE 会同时点按钮 + 录制。
        """
        if QApplication.activeModalWidget() is not None:
            return True
        from PyQt6.QtWidgets import QPushButton
        fw = QApplication.focusWidget()
        if isinstance(fw, QPushButton):
            return True
        return False

    def _on_space(self):
        if self._shortcut_blocked():
            return
        if self._in_capture():
            self.capture_mod.live_view.toggle_recording()

    def _on_save_key(self):
        if self._shortcut_blocked():
            return
        if self._in_capture():
            self.capture_mod.live_view.save_episode()

    def _on_discard_key(self):
        if self._shortcut_blocked():
            return
        if self._in_capture():
            self.capture_mod.live_view.discard_episode()

    def _on_sidebar_changed(self, row: int):
        # 离开旧 module
        old = self.stack.currentWidget()
        if hasattr(old, "on_leave"):
            old.on_leave()
        self.stack.setCurrentIndex(row)
        new = self.stack.currentWidget()
        if hasattr(new, "on_enter"):
            new.on_enter()

    def _on_capture_request_connect(self):
        """P1-1: CaptureModule.on_enter 发来的请求 → 走异步 _hw_action('connect')。
        重复点 / 已连接的情况由 _hw_action 自己挡住。"""
        if self.hw.is_connected():
            return
        if self._hw_thread is not None and self._hw_thread.isRunning():
            return
        self._hw_action("connect")

    def _on_cam_calib_request_connect(self):
        """P2: CamCalib 的 "🔌 标定完成 (重连硬件)" 按钮发来 → 走异步 connect。
        CamCalib 已自己 release 所有 cam,可以安全走 HardwareManager.connect。
        若已连接 → reconnect(用户可能改了 cam mapping,需要重启 streamer)。"""
        if self._hw_thread is not None and self._hw_thread.isRunning():
            return
        # 切到 Capture 模块,用户能立刻看到结果
        try:
            self.sidebar_list.setCurrentRow(0)
        except Exception as e:
            print(f"[cam_calib req_connect switch sidebar] {e!r}")
        action = "reconnect" if self.hw.is_connected() else "connect"
        self._hw_action(action)

    def _on_state_dataset_changed(self, path: Path):
        """Settings 修改 dataset_dir → 推到 RecorderController(IDLE 才接受)."""
        try:
            self.recorder.set_dataset(path, self.state.task)
        except Exception as e:
            print(f"[main_window dataset_changed] {e!r}")

    def _on_state_task_changed(self, task: str):
        """Settings 修改 task → 推到 RecorderController(IDLE 才接受)."""
        if self.recorder.is_saving():
            return
        try:
            self.recorder.set_dataset(self.recorder.dataset_dir, task)
        except Exception as e:
            print(f"[main_window task_changed] {e!r}")

    def _on_state_config_changed(self, cfg: dict):
        """Settings Apply → 把可热更新字段推到下游(目前:fps)."""
        new_fps = cfg.get("fps_default")
        if new_fps is not None:
            try:
                self.recorder.set_fps(int(new_fps))
            except Exception as e:
                print(f"[main_window config_changed fps] {e!r}")

    def _on_recorder_dataset_fallback(self, old_dir: str, new_dir: str):
        """B8: recorder 已自行切到 new_dir 并建好新 _recorder。
        这里只持久化 AppState + 弹窗,**不要** emit dataset_changed / task_changed —
        它们会绕一圈回到 recorder.set_dataset,把刚建好的 _recorder 清掉,导致
        后续 add_frame 全部静默失败、整条 episode 录成空。"""
        from PyQt6.QtWidgets import QMessageBox
        try:
            self.state.set_dataset(Path(new_dir), notify=False)
            self.state.save()
        except Exception as e:
            print(f"[main_window dataset_fallback persist] {e!r}")
        # 直接刷 LiveView header,不走 signal(避免回弹清掉 recorder)
        try:
            self.capture_mod.live_view._update_header()
        except Exception as e:
            print(f"[main_window dataset_fallback header refresh] {e!r}")
        QMessageBox.information(
            self, "Dataset 已自动切换",
            f"原 dataset 无法 resume,已切到新目录:\n{new_dir}\n\n配置已更新。",
        )

    # ──────────────────────────────────────────────────────────────────
    # B1: 左下角硬件状态区
    # ──────────────────────────────────────────────────────────────────
    def _can_probe_subproc(self) -> tuple[bool, str]:
        """子进程跑 can_probe,探 USB-CAN 是否健康。

        为什么:agx_cando SDK _open_device 失败时调 _close_handles 会触发
        Windows heap corruption (0xc0000374),Python try/except 拦不住。
        放主进程 connect = UI 直接崩;放子进程 = 崩了主进程能拿 exit code 弹提示。

        **frozen exe 模式下跳过 probe**:PyInstaller exe 没有 `-m` 模块入口,
        subprocess.run([sys.executable, "-m", ...]) 实际启动的是第二个 exe,
        撞单实例 lock → probe 必失败 + 报"已有实例"。直接返回 (True, "") 让
        connect 走主进程,SDK 崩了主进程跟着崩可接受(频率低且用户会重启 exe)。

        返回 (ok, error_msg)。
        """
        if getattr(sys, "frozen", False):
            # frozen exe: 不跑 probe,让 hw.connect 直接走
            return True, ""
        import subprocess
        ch = str(self.state.can_channel or "0")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "nero_data_ui.app.can_probe", ch],
                capture_output=True, text=True, timeout=15,
                cwd=str(Path(__file__).parent.parent.parent),
            )
        except subprocess.TimeoutExpired:
            return False, "USB-CAN 探测超时 (>15s)。请拔掉适配器,等 2 秒,插回。"
        except Exception as e:
            return False, f"探测启动失败: {e!r}"

        if proc.returncode == 0:
            return True, ""
        # 取 PROBE_ERR: 标记行作为真错,其它都是 SDK 噪音(如 GC __del__ 警告)
        detail = ""
        for line in (proc.stderr or "").splitlines():
            if line.startswith("PROBE_ERR:"):
                detail = line[len("PROBE_ERR:"):].strip()
                break
        if not detail and proc.stderr:
            detail = proc.stderr.strip().splitlines()[-1]
        if proc.returncode == 2:
            return False, (
                f"USB-CAN 连接失败:\n  {detail or '未知错误'}\n\n"
                f"检查: USB-CAN 是否插好 / channel={ch} 是否对 / NERO 机械臂是否上电。"
            )
        # native crash (0xC0000374 等)
        return False, (
            f"USB-CAN 句柄异常(SDK 崩 exit={proc.returncode})。\n\n"
            "请拔掉 USB-CAN 适配器,等 2 秒,插回,然后再点连接。"
        )

    def _hw_action(self, action: str, silent_on_probe_fail: bool = False):
        """点击 连接/重连/断开 按钮 → 起异步线程跑.

        跑期间 3 个按钮全 disable + 状态 label 显示 connecting,
        finished 后由 state_changed 自动刷按钮状态。

        silent_on_probe_fail: True 时(auto-connect 路径)probe 失败不弹窗,
        只静默改状态显示"已断开",避免启动时烦用户。"""
        if self._hw_thread is not None and self._hw_thread.isRunning():
            return  # 防重复点击
        # P0-B: 录制中点 "⏏ 断开" / "🔁 重连" 会让硬件在录制中断开,
        # cam_stalled 要 ~1s 才 auto_pause,这 1s 用户以为还在录但 add_frame 已停。
        # 拒绝在 RECORDING/PAUSED/SAVE_FAILED 状态下断开硬件。
        if action in ("disconnect", "reconnect") and self.recorder.state() in (
            RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED
        ):
            from PyQt6.QtWidgets import QMessageBox
            _state_name = self.recorder.state().name
            QMessageBox.warning(
                self,
                tr("dlg.title.recording_unfinished", "Recording unfinished"),
                tr("dlg.msg.recording_unfinished_hw_prefix",
                   "Current episode is unfinished")
                + f" (state={_state_name}).\n"
                + tr("dlg.msg.save_or_discard_first",
                     "Please SAVE or DISCARD current episode before disconnecting/reconnecting."),
            )
            return

        # connect 前先子进程探 USB-CAN,避免 SDK heap corruption 拖垮 UI
        # reconnect 不探:UI 自己刚 disconnect 完,接下来 connect 必撞 probe 子进程
        # 抢同一 USB-CAN device(实测 SDK 单独 reconnect 没问题,加 probe 反而坏)
        if action == "connect" and not self._is_software_teleop():
            # software_teleop 不跑旧 can_probe: realstack 连接前自己只读扫描各通道 (can_detect), 而 probe 固定开
            # can_channel 那根 (双适配器时可能是主臂总线) 再 robot.disconnect
            from PyQt6.QtWidgets import QMessageBox
            self.hw_status_label.setText(
                f"<span style='color:{COLORS['warn']};'>● </span>"
                + tr("hw.state.probing", "Probing USB-CAN ...")
            )
            QApplication.processEvents()   # 让 label 立刻显示
            ok, err = self._can_probe_subproc()
            if not ok:
                # 探测崩 / 软失败 — 状态回到"已断开",不进真 connect
                self.hw_status_label.setText(
                    f"<span style='color:{COLORS['rec']};'>● </span>"
                    + tr("hw.state.disconnected", "Disconnected")
                    + " — " + tr("hw.state.probe_failed", "probe failed")
                )
                self.hw_connect_btn.setEnabled(True)
                self.hw_reconnect_btn.setEnabled(False)
                self.hw_disconnect_btn.setEnabled(False)
                if not silent_on_probe_fail:
                    QMessageBox.warning(self, "USB-CAN 不可用", err)
                else:
                    # 启动 auto-connect 失败 — 状态栏短提示一下,不弹模态
                    self.statusBar().showMessage(
                        f"USB-CAN 未连上,可手动点 '🔌 连接' 重试({err.splitlines()[0][:60]})", 8000
                    )
                return

        # software_teleop: 连接 = 起 100 Hz 控制环; 写盘器 (打开 dataset, 持 GIL ~1 s) 必须在此之前开好,
        # 否则首次 SPACE 在 GUI 线程开 dataset → 主臂读数陈旧 → teleop_lost (2026-11-10 上机实测)
        if action in ("connect", "reconnect") and self._is_software_teleop():
            prep = getattr(self.recorder, "prepare_writer", None)
            if prep is not None:
                self.hw_status_label.setText(
                    f"<span style='color:{COLORS['warn']};'>● </span>准备数据集 ...")
                QApplication.processEvents()
                err = prep()
                if err:
                    self.statusBar().showMessage(f"数据集预打开失败 (按 SPACE 时再报): {err[:80]}", 8000)

        # 全部 disable,等线程 finished
        for b in (self.hw_connect_btn, self.hw_reconnect_btn, self.hw_disconnect_btn):
            b.setEnabled(False)
        # 显示"连接中..."(disconnect 也用同样占位,因为也是阻塞调用)
        _action_text = {
            "connect": tr("hw.action.connecting", "Connecting ..."),
            "reconnect": tr("hw.action.reconnecting", "Reconnecting ..."),
            "disconnect": tr("hw.action.disconnecting", "Disconnecting ..."),
        }.get(action, "...")
        self.hw_status_label.setText(
            f"<span style='color:{COLORS['warn']};'>● </span>{_action_text}"
        )
        self._hw_thread = _HwConnectThread(self.hw, action, parent=self)
        self._hw_thread.finished_ok.connect(self._on_hw_thread_done)
        self._hw_thread.finished_err.connect(self._on_hw_thread_err)
        self._hw_thread.finished.connect(self._on_hw_thread_cleanup)
        self._hw_thread.start()

    def _on_hw_thread_done(self, action: str, ok: bool):
        # 不在这里改 label/按钮 — state_changed 已经在 hw 内部 emit 过,
        # _on_hw_state_changed 会重画一致的状态。这里只在失败时弹一行提示。
        if not ok:
            self.hw_err_label.setText(f"last: {action} failed")

    def _on_hw_thread_err(self, action: str, err: str):
        # 线程内部抛 (一般不到这里 — hw.connect 自己已 catch)
        self.hw_err_label.setText(f"last err: {action} → {err}")
        print(f"[_HwConnectThread {action}] {err}")

    def _on_hw_thread_cleanup(self):
        # QThread.finished — 释放线程引用
        # 同时按当前 hw state 重画按钮 (防 state_changed 在 thread 跑完前已 emit)
        try:
            self._on_hw_state_changed(self.hw._state)
        except Exception as e:
            print(f"[_on_hw_thread_cleanup repaint] {e!r}")
        if self._hw_thread is not None:
            self._hw_thread.deleteLater()
            self._hw_thread = None

    def _on_hw_state_changed(self, state: str):
        """订阅 hw.state_changed,更新 label + 按钮 enabled."""
        # 富文本染色,emoji + 颜色 span(emoji 在 Windows 不上色,加个色块更明显)
        text_map = {
            "connected":    f"<span style='color:{COLORS['ok']};'>● </span>"
                            + tr("hw.state.connected", "Connected"),
            "connecting":   f"<span style='color:{COLORS['warn']};'>● </span>"
                            + tr("hw.state.connecting", "Connecting ..."),
            "disconnected": f"<span style='color:{COLORS['muted']};'>● </span>"
                            + tr("hw.state.disconnected", "Disconnected"),
            "error":        f"<span style='color:{COLORS['rec']};'>● </span>"
                            + tr("hw.state.error", "Error"),
        }
        text = text_map.get(state, f"● {state}")
        if state == "connected" and self._is_software_teleop():
            text += f"<br><span style='color:{COLORS['rec']};font-weight:bold;'>从臂已使能 (软件遥操)</span>"
        self.hw_status_label.setText(text)

        # 线程跑期间 (_hw_thread 非 None 且 isRunning) 全 disable
        thread_busy = self._hw_thread is not None and self._hw_thread.isRunning()
        if thread_busy or state == "connecting":
            for b in (self.hw_connect_btn, self.hw_reconnect_btn, self.hw_disconnect_btn):
                b.setEnabled(False)
            return

        if state == "connected":
            self.hw_connect_btn.setEnabled(False)
            self.hw_reconnect_btn.setEnabled(True)
            self.hw_disconnect_btn.setEnabled(True)
            self.hw_err_label.setText("")  # 连上就清错误
        elif state in ("disconnected", "error"):
            self.hw_connect_btn.setEnabled(True)
            self.hw_reconnect_btn.setEnabled(False)
            self.hw_disconnect_btn.setEnabled(False)
        else:
            # 未知 state — 保守全 disable
            for b in (self.hw_connect_btn, self.hw_reconnect_btn, self.hw_disconnect_btn):
                b.setEnabled(False)

    def _on_hw_error_occurred(self, category: str, detail: str):
        # 只显示最近 1 条 (取 category + detail 前 60 字符)
        d = detail if len(detail) <= 60 else detail[:57] + "..."
        self.hw_err_label.setText(f"last err: {category}: {d}")

    # ──────────────────────────────────────────────────────────────────
    # B2: 状态栏 4 lamp (CAN / wrist / high / M/S)
    # ──────────────────────────────────────────────────────────────────
    @staticmethod
    def _lamp_html(color: str, name: str) -> str:
        return f"<span style='color:{color};'>●</span> <span>{name}</span>"

    def _refresh_lamps_disconnected(self):
        muted = COLORS["muted"]
        self.lamp_can.setText(self._lamp_html(muted, tr("lamp.can", "CAN")))
        self.lamp_wrist.setText(self._lamp_html(muted, tr("lamp.wrist", "wrist")))
        self.lamp_high.setText(self._lamp_html(muted, tr("lamp.high", "high")))
        self.lamp_ms.setText(self._lamp_html(muted, tr("lamp.ms", "M/S")))

    def _on_hw_state_changed_for_lamps(self, state: str):
        if state != "connected":
            self._refresh_lamps_disconnected()

    def _on_health_update(self, h: dict):
        """1Hz health 更新 → 4 lamp 着色."""
        ok = COLORS["ok"]
        warn = COLORS["warn"]
        bad = COLORS["rec"]
        muted = COLORS["muted"]

        h_can = h.get("can", {}) or {}
        h_w = h.get("cam_wrist", {}) or {}
        h_h = h.get("cam_high", {}) or {}

        # ── CAN: leader/follower alive ──
        l_alive = bool(h_can.get("leader_joints_alive", False))
        f_alive = bool(h_can.get("follower_joints_alive", False))
        # C2: USB-CAN 物理离线 > CAN dead 优先, 直接红 + 文字 "断开"
        can_disc = bool(h_can.get("disconnected", False))
        # snapshot age (ms) — 若 health 没给(disconnected) → muted
        l_age = h_can.get("leader_joints_age_ms", -1)
        f_age = h_can.get("follower_joints_age_ms", -1)
        if can_disc:
            self.lamp_can.setText(self._lamp_html(bad, tr("lamp.can_disconnected", "CAN disconnected")))
        elif l_age < 0 and f_age < 0:
            self.lamp_can.setText(self._lamp_html(muted, tr("lamp.can", "CAN")))
        else:
            # 取两者中较"老"的那个判定
            ages = [a for a in (l_age, f_age) if a >= 0]
            worst = max(ages) if ages else -1
            if l_alive and f_alive and worst < 2000:
                can_color = ok
            elif (l_alive or f_alive) and worst < 5000:
                can_color = warn
            else:
                can_color = bad
            self.lamp_can.setText(self._lamp_html(can_color, tr("lamp.can", "CAN")))

        # ── cam_wrist ──
        # C1: cam 的 disconnected 标志优先, 显示 "重连中"
        w_disc = bool(h_w.get("disconnected", False))
        wa = h_w.get("frame_age_ms", -1)
        if w_disc:
            self.lamp_wrist.setText(self._lamp_html(warn, tr("lamp.wrist_reconnecting", "wrist reconnecting")))
        else:
            if wa < 0:
                w_color = muted
            elif wa < 500:
                w_color = ok
            elif wa < 2000:
                w_color = warn
            else:
                w_color = bad
            self.lamp_wrist.setText(self._lamp_html(w_color, tr("lamp.wrist", "wrist")))

        # ── cam_high ──
        h_disc = bool(h_h.get("disconnected", False))
        ha = h_h.get("frame_age_ms", -1)
        if h_disc:
            self.lamp_high.setText(self._lamp_html(warn, tr("lamp.high_reconnecting", "high reconnecting")))
        else:
            if ha < 0:
                h_color = muted
            elif ha < 500:
                h_color = ok
            elif ha < 2000:
                h_color = warn
            else:
                h_color = bad
            self.lamp_high.setText(self._lamp_html(h_color, tr("lamp.high", "high")))

        # ── M/S 同步度 ──
        # 简化版 (plan B2 末): 只看当前 max diff,>5° → 红;否则绿
        # leader/follower 都 alive 才有意义;否则 muted
        if not (l_alive and f_alive):
            ms_color = muted
        else:
            try:
                leader = self.hw.get_leader_snapshot()
                follower = self.hw.get_follower_snapshot()
                if leader is None or follower is None:
                    ms_color = muted
                else:
                    diffs = [
                        abs(l - f)
                        for l, f in zip(leader.joints_deg[:7], follower.joints_deg[:7])
                    ]
                    max_diff = max(diffs) if diffs else 0.0
                    ms_color = bad if max_diff > 5.0 else ok
            except Exception:
                ms_color = muted
        self.lamp_ms.setText(self._lamp_html(ms_color, tr("lamp.ms", "M/S")))

    # ──────────────────────────────────────────────────────────────────
    # C1/C2: cam reconnected / can disconnected 状态栏短提示
    # ──────────────────────────────────────────────────────────────────
    def _on_cam_reconnected(self, name: str):
        try:
            self.statusBar().showMessage(f"{name} 摄像头已自动重连", 3000)
        except Exception as e:
            print(f"[_on_cam_reconnected] {e!r}")

    def _on_can_disconnected_signal(self):
        try:
            self.statusBar().showMessage(
                "CAN 断开,请检查 USB-CAN 适配器,然后点左下角 '🔁 重连'", 8000)
        except Exception as e:
            print(f"[_on_can_disconnected_signal] {e!r}")

    def _on_can_reconnected_signal(self):
        """P1-3: HardwareManager.can_reconnected (latch True→False 边沿) → toast."""
        try:
            self.statusBar().showMessage(
                "CAN 已恢复,可按 SPACE 继续录制", 3000)
        except Exception as e:
            print(f"[_on_can_reconnected_signal] {e!r}")

    # ──────────────────────────────────────────────────────────────────
    # B3: 状态栏 Task / Dataset
    # ──────────────────────────────────────────────────────────────────
    def _refresh_task_label(self):
        task = self.state.task or "-"
        ds = self.state.dataset_dir
        if ds is None:
            ds_disp = "-"
            ds_full = ""
        else:
            ds_disp = ds.name or str(ds)
            ds_full = str(ds)
        self.task_label.setText(f"Task: {task}  |  Dataset: {ds_disp}")
        if ds_full:
            self.task_label.setToolTip(f"Dataset 全路径:\n{ds_full}")
        else:
            self.task_label.setToolTip("")

    def _finalize_on_close(self, ep_count: int):
        """A2: 关窗前问用户是否补 stats.json,选 yes 走后台 finalize + 进度对话框.

        实测纯 numpy aggregate < 10ms,理论上同步调即可;但 plan 要求进度对话框
        (防御未来 LeRobot 改重 + 防呆),用 QProgressDialog 0..0 indeterminate +
        QThread + spin wait + processEvents,跟 SAVING 等待路径同款。
        """
        from PyQt6.QtWidgets import QMessageBox, QProgressDialog
        # auto_finalize_on_close=True(默认):跳过弹窗,无声走 finalize(进度对话框可见)
        if not bool(getattr(self.state, "auto_finalize_on_close", False)):
            ans = QMessageBox.question(
                self, "生成 dataset 统计 (stats.json)?",
                f"当前 dataset 已有 {ep_count} 条 episode。\n\n"
                "训练 ACT / π0 等 policy 时需要 meta/stats.json(归一化用)。\n"
                "现在生成?(实测 < 1 秒)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        # 起一个 indeterminate 进度对话框 + spin wait
        dlg = QProgressDialog("正在计算 stats.json ...", None, 0, 0, self)
        dlg.setWindowTitle("Finalize dataset")
        dlg.setWindowModality(Qt.WindowModality.ApplicationModal)
        dlg.setMinimumDuration(0)
        dlg.setCancelButton(None)

        result = {"ok": False, "info": None, "err": None}

        def _on_ok(r):
            result["ok"] = True
            result["info"] = r

        def _on_fail(e):
            result["ok"] = False
            result["err"] = e

        self.recorder.finalize_succeeded.connect(_on_ok)
        self.recorder.finalize_failed.connect(_on_fail)
        try:
            self.recorder.finalize_dataset()
            dlg.show()
            import time as _t
            deadline = _t.monotonic() + 30.0
            while self.recorder.is_finalizing() and _t.monotonic() < deadline:
                QApplication.processEvents()
                _t.sleep(0.02)
            dlg.close()
        finally:
            try:
                self.recorder.finalize_succeeded.disconnect(_on_ok)
            except (TypeError, RuntimeError):
                pass
            try:
                self.recorder.finalize_failed.disconnect(_on_fail)
            except (TypeError, RuntimeError):
                pass

        # P1-3: deadline 到 + 信号都没 fire(result 三字段全初值)→ finalize 超时,
        # 不能静默通过让用户以为已写盘。要明确告知去 Maintenance tab 手动重跑。
        if not result["ok"] and result["info"] is None and result["err"] is None:
            QMessageBox.warning(
                self, "Finalize 超时",
                "stats.json finalize 超过 30 秒未完成。\n"
                "请稍后手动到 Tools → Maintenance → Finalize current dataset 重跑。",
            )
        elif result["err"]:
            QMessageBox.warning(
                self, "stats.json 生成失败",
                f"训练前需手动跑 finalize:\n\n{result['err']}",
            )
        elif result["info"] is not None and not result["info"].get("wrote"):
            # 没写(0 ep 或 ep_stats 空) — 不打扰
            pass
        # 成功默认静默关窗;若想报路径可在状态栏 showMessage

    def closeEvent(self, event):
        # B2: RECORDING / PAUSED 中关窗 → 弹三选项,避免无声丢失 buffer
        from PyQt6.QtWidgets import QMessageBox
        if self.recorder.state() in (RecState.RECORDING, RecState.PAUSED):
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("录制未保存")
            box.setText(
                f"当前 episode 未保存(已采 {self.recorder.frame_count()} 帧)。\n"
                "关闭窗口前要先处理这条 episode:"
            )
            btn_save = box.addButton("保存并退出", QMessageBox.ButtonRole.AcceptRole)
            btn_discard = box.addButton("丢弃并退出", QMessageBox.ButtonRole.DestructiveRole)
            btn_cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_cancel:
                event.ignore()
                return
            if clicked is btn_save:
                try:
                    # P1-B: 走 LiveView.save_episode() 而非 recorder.save() —
                    # 走完整守门(auto_discard_short + 主从偏差 max_diff 确认),
                    # closeEvent 是用户收尾时刻,更需检查不要塞脏数据。
                    self.capture_mod.live_view.save_episode()
                except Exception as e:
                    print(f"[closeEvent live_view.save_episode] {e!r}")
            elif clicked is btn_discard:
                try:
                    self.recorder.discard()
                except Exception as e:
                    print(f"[closeEvent recorder.discard] {e!r}")

        # B2: 等 SAVING 完成 — 必须 spin loop + processEvents,
        # 不能 thread.wait() 阻塞事件循环(_SaveThread.succeeded 走 QueuedConnection
        # 派发到 _on_save_ok 才会把 _save_thread 置 None,wait() 会死锁)
        import time as _t
        if self.recorder.is_saving():
            self.statusBar().showMessage("正在保存最后一条 episode,请稍候...")
            deadline = _t.monotonic() + 30.0
            while self.recorder.is_saving() and _t.monotonic() < deadline:
                QApplication.processEvents()
                _t.sleep(0.05)
            if self.recorder.is_saving():
                # B2/R3: 不给"硬关"出口 — _save_thread 仍在跑就关窗 = 必崩
                # "QThread: Destroyed while thread is still running"。
                # 只允许继续等待,直到保存完成。
                QMessageBox.information(
                    self, "保存仍在进行",
                    "保存超过 30 秒还没完成。\n"
                    "为避免数据损坏与 QThread 崩溃,请继续等待保存完成后再关闭。",
                )
                event.ignore()
                return

        # P0-1: SAVING 已完成但变成了 SAVE_FAILED → buffer 还在内存,关窗会丢。
        # 必须显式问用户:重试 / 丢弃 / 取消关窗。
        # 触发路径:closeEvent 头部 RECORDING/PAUSED → 选"保存并退出" → save() →
        #          后台失败 → state=SAVE_FAILED → spin loop 因 is_saving()==False 立即退出
        #          → 老路径直接 event.accept() 把进程关掉,episode_buffer 蒸发。
        if self.recorder.state() == RecState.SAVE_FAILED:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Critical)
            box.setWindowTitle("保存失败")
            box.setText(
                "保存最后一条 episode 失败,buffer 还在内存。\n"
                "关窗会丢失这条数据。"
            )
            btn_retry = box.addButton("重试保存", QMessageBox.ButtonRole.AcceptRole)
            btn_discard = box.addButton("丢弃并关闭", QMessageBox.ButtonRole.DestructiveRole)
            btn_cancel = box.addButton("取消关闭", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_cancel)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_cancel:
                event.ignore()
                return
            if clicked is btn_retry:
                try:
                    self.recorder.save()
                except Exception as e:
                    print(f"[closeEvent SAVE_FAILED retry] {e!r}")
                # 再等一次后台保存
                self.statusBar().showMessage("正在重试保存,请稍候...")
                deadline = _t.monotonic() + 30.0
                while self.recorder.is_saving() and _t.monotonic() < deadline:
                    QApplication.processEvents()
                    _t.sleep(0.05)
                if self.recorder.state() != RecState.IDLE:
                    # 仍未成功(仍在 SAVING 或又一次 SAVE_FAILED)→ 让用户主界面处理
                    QMessageBox.information(
                        self, "保存仍失败",
                        "请回到主界面手动 SAVE / DISCARD,然后再关窗。",
                    )
                    event.ignore()
                    return
            elif clicked is btn_discard:
                try:
                    self.recorder.discard()
                except Exception as e:
                    print(f"[closeEvent SAVE_FAILED discard] {e!r}")

        # A2: SAVING 已完成 → 若 dataset 有 ≥1 条 ep,问用户是否补 stats.json
        # (LeRobot 训练 / 部分 policy 加载路径直接读 meta/stats.json,缺了会现算或报错)
        try:
            ep_count = self.recorder.saved_episode_count()
        except Exception as e:
            print(f"[closeEvent saved_episode_count] {e!r}")
            ep_count = 0
        # 2026-11-10 czj 定: 自动重算默认关 → 关时只有本次会话存过 episode 才问 (没录过不碰 stats.json)
        auto = bool(getattr(self.state, "auto_finalize_on_close", False))
        if ep_count >= 1 and (auto or self._session_saved_eps > 0):
            self._finalize_on_close(ep_count)

        # 离开当前 module
        cur = self.stack.currentWidget()
        if hasattr(cur, "on_leave"):
            try:
                cur.on_leave()
            except Exception:
                pass
        # 释放硬件 — 必须先等 _hw_thread(reconnect/connect/disconnect)结束,
        # 否则后台线程还在动 self.robot/self.can/self.cam_*,主线程 disconnect 撞 race,
        # Windows candleLight 句柄会卡死,下次启动 cando_open failed 要重插 USB-CAN
        if self._hw_thread is not None and self._hw_thread.isRunning():
            self.statusBar().showMessage("等待硬件操作完成...")
            self._hw_thread.wait(10000)
        # P1-A: 兜底 — 走完 SAVING / SAVE_FAILED 后,如果 recorder 状态还不是 IDLE
        # (空 buffer save() 早退、用户取消 max_diff 弹窗等场景),_record_thread
        # 可能仍在跑。下面 hw.disconnect() 会把 cam 设 None,record thread 继续读
        # None 进程退出时 QThread 析构警告/崩。显式 discard() 内部走
        # _stop_record_thread + 清 buffer + _reset_episode。
        if self.recorder.state() != RecState.IDLE:
            try:
                self.recorder.discard()
            except Exception as e:
                print(f"[closeEvent fallback discard] {e!r}")

        try:
            self.hw.disconnect()
        except Exception as e:
            print(f"[closeEvent hw] {e!r}")
        # TODO S16: Exporter QThread (ToolsModule.exporter._thread) 在压缩中关窗
        # 还是会被 Python GC,目前 _cleanup 只在 finished/error 信号触发,需要在
        # 这里也 quit/wait — 等 S16 一起改
        self.state.save()
        event.accept()
