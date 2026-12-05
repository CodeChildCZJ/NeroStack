"""Settings tab — 精简分组: 常用采集设置 / 外观与界面 / 高级与兼容设置 (默认折叠)."""
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLineEdit, QSpinBox,
    QCheckBox, QComboBox, QPushButton, QFileDialog, QLabel, QMessageBox,
    QScrollArea,
)

from nero_data_ui.app.state import get_app_state
from nero_data_ui.app.i18n import tr
from nero_data_ui.app.paths import CAM_MAPPING_FILE, DATA_ROOT
from nero_data_ui.app.theme import COLORS
from nero_data_ui.widgets.collapsible import CollapsibleSection
from nero_data_ui.controllers.recorder_controller import RecState
from nero_data_ui.controllers import backend_select


DEFAULTS = {
    "fps_default": 30,
    "dataset_dir": "",
    "task": "",
    "cam_mapping_file": str(CAM_MAPPING_FILE),
    "can_channel": "0",
    "recording_warn_low_fps": True,
    "auto_discard_short": False,
    "theme": "dark",
    "language": "zh",
    "show_details_default": False,
    "target_episodes": 30,
    "target_episode_seconds": 15,
    "auto_finalize_on_close": False,
    "hardware_backend": backend_select.build_default(),
    "collect_mode": "software_teleop",
    "collect_profile": "collect_software_fast",
}

COLLECT_MODE_ITEMS = (
    ("software_teleop  (推荐: 主臂单独 USB-CAN, PC 转发)", "software_teleop"),
    ("firmware_linkage  (旧接线: 主从共总线固件联动)", "firmware_linkage"),
)
COLLECT_PROFILE_ITEMS = (
    ("collect_software_fast  (100 Hz 环 + streaming_js, 推荐)", "collect_software_fast"),
    ("collect_software  (30 Hz movej)", "collect_software"),
)


class SettingsTab(QWidget):
    def __init__(self, recorder=None):
        super().__init__()
        self.state = get_app_state()
        self.recorder = recorder

        # ── 1. 常用采集设置 ───────────────────────────────────────────
        cap_form = QFormLayout()
        cap_form.setContentsMargins(12, 10, 12, 10)
        cap_form.setSpacing(8)

        self.le_dataset = QLineEdit()
        self.le_dataset.setPlaceholderText("如 nero_data/raw/socket/v1")
        self.btn_browse_ds = QPushButton("选择...")
        self.btn_browse_ds.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_browse_ds.clicked.connect(self._browse_dataset_dir)
        ds_row = QHBoxLayout()
        ds_row.setContentsMargins(0, 0, 0, 0)
        ds_row.setSpacing(6)
        ds_row.addWidget(self.le_dataset, 1)
        ds_row.addWidget(self.btn_browse_ds)
        ds_wrap = QWidget()
        ds_wrap.setLayout(ds_row)

        self.le_task = QLineEdit()
        self.le_task.setPlaceholderText("训练用语言标签，也可在采集页顶部直接修改")

        self.sb_target_eps = QSpinBox()
        self.sb_target_eps.setRange(1, 200)
        self.sb_target_eps.setSuffix(" 条")

        self.sb_target_secs = QSpinBox()
        self.sb_target_secs.setRange(5, 120)
        self.sb_target_secs.setSuffix(" 秒")

        self.cb_warn_low = QCheckBox("录制帧率偏低时提示 (< 目标 85%)")
        self.cb_auto_discard = QCheckBox("自动丢弃超短 episode (< 3 秒)")

        cap_form.addRow("输出目录", ds_wrap)
        cap_form.addRow("任务描述", self.le_task)
        cap_form.addRow("目标采集条数", self.sb_target_eps)
        cap_form.addRow("单条期望时长", self.sb_target_secs)
        cap_form.addRow("", self.cb_warn_low)
        cap_form.addRow("", self.cb_auto_discard)

        sec_cap = CollapsibleSection("常用采集设置", expanded=True)
        sec_cap.set_content_layout(cap_form)

        # ── 2. 外观与界面 ─────────────────────────────────────────────
        ui_form = QFormLayout()
        ui_form.setContentsMargins(12, 10, 12, 10)
        ui_form.setSpacing(8)

        self.cmb_theme = QComboBox()
        self.cmb_theme.addItems(["dark", "light"])
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItem("中文 (zh)", "zh")
        self.cmb_lang.addItem("English (en)", "en")
        self.cb_details = QCheckBox("启动时默认展开关节遥测面板")

        ui_form.addRow("界面主题", self.cmb_theme)
        ui_form.addRow("界面语言", self.cmb_lang)
        ui_form.addRow("", self.cb_details)

        sec_ui = CollapsibleSection("外观与界面", expanded=True)
        sec_ui.set_content_layout(ui_form)

        # ── 3. 高级 / 兼容设置 (默认折叠) ────────────────────────────
        adv_form = QFormLayout()
        adv_form.setContentsMargins(12, 10, 12, 10)
        adv_form.setSpacing(8)

        self.cmb_backend = QComboBox()
        self.cmb_backend.addItem("legacy (旧采集路径)", backend_select.LEGACY)
        self.cmb_backend.addItem("realstack (推荐)", backend_select.REALSTACK)

        self.cmb_collect_mode = QComboBox()
        for _label, _val in COLLECT_MODE_ITEMS:
            self.cmb_collect_mode.addItem(_label, _val)

        self.cmb_collect_profile = QComboBox()
        for _label, _val in COLLECT_PROFILE_ITEMS:
            self.cmb_collect_profile.addItem(_label, _val)

        self.sb_fps = QSpinBox()
        self.sb_fps.setRange(5, 60)
        self.sb_fps.setSuffix(" fps")

        self.le_can = QLineEdit()
        self.le_can.setPlaceholderText("软件遥操下自动扫描识别")

        self.le_cam_map = QLineEdit()
        btn_browse_cam = QPushButton("选择...")
        btn_browse_cam.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_browse_cam.clicked.connect(self._browse_cam_file)
        cam_row = QHBoxLayout()
        cam_row.setContentsMargins(0, 0, 0, 0)
        cam_row.setSpacing(6)
        cam_row.addWidget(self.le_cam_map, 1)
        cam_row.addWidget(btn_browse_cam)
        cam_wrap = QWidget()
        cam_wrap.setLayout(cam_row)

        self.cb_auto_finalize = QCheckBox("关窗时自动生成 LeRobot meta/stats.json (仅 LeRobot 格式有效)")

        adv_note = QLabel("注: 当前默认软件遥操模式下，CAN 通道自动扫描、帧率由 Teleop profile 决定，通常无需修改本区。")
        adv_note.setObjectName("mutedText")
        adv_note.setWordWrap(True)

        adv_form.addRow(adv_note)
        adv_form.addRow("硬件后端", self.cmb_backend)
        adv_form.addRow("采集模式", self.cmb_collect_mode)
        adv_form.addRow("Teleop profile", self.cmb_collect_profile)
        adv_form.addRow("默认 FPS (旧模式)", self.sb_fps)
        adv_form.addRow("CAN 通道偏好", self.le_can)
        adv_form.addRow("相机映射文件", cam_wrap)
        adv_form.addRow("", self.cb_auto_finalize)

        sec_adv = CollapsibleSection("高级 / 兼容设置 (软件遥操下一般无需修改)", expanded=False)
        sec_adv.set_content_layout(adv_form)

        # ── 底部操作栏 ────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_apply = QPushButton("保存并应用")
        self.btn_apply.setObjectName("primaryBtn")
        self.btn_reset = QPushButton("恢复默认")
        for b in (self.btn_apply, self.btn_reset):
            b.setMinimumHeight(34)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_apply.clicked.connect(self._apply)
        self.btn_reset.clicked.connect(self._reset_defaults)
        self.status_banner = QLabel("")
        self.status_banner.setObjectName("mutedText")
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_reset)
        btn_row.addSpacing(8)
        btn_row.addWidget(self.status_banner, 1)

        # 滚动容器
        inner = QWidget()
        inner_lay = QVBoxLayout(inner)
        inner_lay.setContentsMargins(12, 12, 12, 12)
        inner_lay.setSpacing(10)
        inner_lay.addWidget(sec_cap)
        inner_lay.addWidget(sec_ui)
        inner_lay.addWidget(sec_adv)
        inner_lay.addLayout(btn_row)
        inner_lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.viewport().setAutoFillBackground(False)
        inner.setAutoFillBackground(False)
        scroll.setWidget(inner)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self._load_from_state()

        if self.recorder is not None:
            try:
                self.recorder.state_changed.connect(self._on_recorder_state_changed)
                self._refresh_dataset_task_enabled(self.recorder.state())
            except Exception as e:
                print(f"[SettingsTab subscribe recorder.state_changed] {e!r}")

    # ---- 生命周期 ----
    def on_enter(self):
        self._load_from_state()
        self._refresh_fps_enabled()
        self.status_banner.setText("")
        if self.recorder is not None:
            try:
                self._refresh_dataset_task_enabled(self.recorder.state())
            except Exception as e:
                print(f"[SettingsTab.on_enter refresh dataset enabled] {e!r}")

    def on_leave(self):
        pass

    # ---- 读写 ----
    def _load_from_state(self):
        self.sb_fps.setValue(int(self.state.fps_default))
        self.le_dataset.setText(str(self.state.dataset_dir) if self.state.dataset_dir else "")
        self.le_task.setText(self.state.task or "")
        self.le_cam_map.setText(
            getattr(self.state, "cam_mapping_file", None)
            or DEFAULTS["cam_mapping_file"]
        )
        self.le_can.setText(str(self.state.can_channel))
        self._loaded_backend = (
            backend_select.env_backend()
            or backend_select.frozen_backend()
            or getattr(self.state, "hardware_backend", None)
            or backend_select.build_default()
        )
        _bi = self.cmb_backend.findData(self._loaded_backend)
        self.cmb_backend.setCurrentIndex(_bi if _bi >= 0 else 0)
        if backend_select.config_applies():
            self.cmb_backend.setEnabled(True)
            self.cmb_backend.setToolTip("源码运行时生效: 写入 config.json 的 hardware_backend, 重启 UI 生效。")
        else:
            self.cmb_backend.setEnabled(False)
            _why = (
                f"环境变量 NERO_UI_BACKEND={backend_select.env_backend()}"
                if backend_select.env_backend()
                else f"本 exe 固定为 {backend_select.frozen_backend()} 后端"
            )
            self.cmb_backend.setToolTip(f"{_why}; 本设置只对源码运行 (python -m nero_data_ui) 生效。")

        _mi = self.cmb_collect_mode.findData(getattr(self.state, "collect_mode", None) or DEFAULTS["collect_mode"])
        self.cmb_collect_mode.setCurrentIndex(_mi if _mi >= 0 else 0)
        _pi = self.cmb_collect_profile.findData(
            getattr(self.state, "collect_profile", None) or DEFAULTS["collect_profile"]
        )
        self.cmb_collect_profile.setCurrentIndex(_pi if _pi >= 0 else 0)
        self._loaded_collect = (self.cmb_collect_mode.currentData(), self.cmb_collect_profile.currentData())

        self.cb_warn_low.setChecked(bool(self.state.recording_warn_low_fps))
        self.cb_auto_discard.setChecked(bool(self.state.auto_discard_short))
        self.sb_target_eps.setValue(int(getattr(self.state, "target_episodes", 30)))
        self.sb_target_secs.setValue(int(getattr(self.state, "target_episode_seconds", 15)))
        self.cb_auto_finalize.setChecked(bool(getattr(self.state, "auto_finalize_on_close", False)))
        self.cmb_theme.setCurrentText(self.state.theme)
        idx = self.cmb_lang.findData(self.state.language)
        self.cmb_lang.setCurrentIndex(idx if idx >= 0 else 0)
        self.cb_details.setChecked(bool(getattr(self.state, "show_details_default", False)))

    def _on_recorder_state_changed(self, st):
        self._refresh_dataset_task_enabled(st)

    def _refresh_dataset_task_enabled(self, st):
        if st == RecState.IDLE:
            enabled = True
            tt = ""
        else:
            enabled = False
            tt = (
                f"当前状态 {getattr(st, 'name', st)}: 正在录制或有未保存数据，\n"
                "请先保存或丢弃当前 episode 后再切换目录 / 任务。"
            )
        self.le_dataset.setEnabled(enabled)
        self.btn_browse_ds.setEnabled(enabled)
        self.le_task.setEnabled(enabled)
        for w in (self.le_dataset, self.btn_browse_ds, self.le_task):
            w.setToolTip(tt)

    def _refresh_fps_enabled(self):
        has_recorder = (
            self.recorder is not None
            and getattr(self.recorder, "_recorder", None) is not None
        )
        is_sw = bool(self.recorder is not None and getattr(self.recorder, "is_software_teleop", False))
        if is_sw:
            self.sb_fps.setEnabled(False)
            self.sb_fps.setToolTip("软件遥操模式下采集帧率由 Teleop profile 决定 (默认 30 fps)。")
        elif has_recorder:
            self.sb_fps.setEnabled(False)
            self.sb_fps.setToolTip("当前 dataset 已打开，需切换到新目录后才能改 fps。")
        else:
            self.sb_fps.setEnabled(True)
            self.sb_fps.setToolTip("旧模式录制 fps。")

    def _apply(self):
        if self.recorder is not None and self.recorder.state() != RecState.IDLE:
            cur_ds = str(self.state.dataset_dir) if self.state.dataset_dir else ""
            cur_task = self.state.task or ""
            ds_changed = self.le_dataset.text().strip() != cur_ds
            task_changed = self.le_task.text() != cur_task
            if ds_changed or task_changed:
                QMessageBox.warning(
                    self, "录制中无法切换",
                    "当前不在待机状态，无法切换目录 / 任务。\n请先保存或丢弃当前 episode。",
                )
                self.le_dataset.setText(cur_ds)
                self.le_task.setText(cur_task)
                return

        old_can = str(self.state.can_channel)
        old_cam_file = getattr(self.state, "cam_mapping_file", None) or DEFAULTS["cam_mapping_file"]
        old_lang = str(self.state.language)

        new_fps = int(self.sb_fps.value())
        ds = self.le_dataset.text().strip()
        new_ds: Optional[Path] = Path(ds) if ds else None
        new_task = self.le_task.text().strip()
        new_cam_file = self.le_cam_map.text().strip() or DEFAULTS["cam_mapping_file"]
        new_can = self.le_can.text().strip() or "0"
        new_theme = self.cmb_theme.currentText()
        new_backend = self.cmb_backend.currentData() or backend_select.build_default()
        old_backend = getattr(self, "_loaded_backend", new_backend)
        if not self.cmb_backend.isEnabled():
            new_backend = old_backend
        theme_changed = (new_theme != self.state.theme)

        if new_task != self.state.task:
            self.state.set_task(new_task)
        if new_ds != self.state.dataset_dir:
            self.state.set_dataset(new_ds)

        self.state.recording_warn_low_fps = self.cb_warn_low.isChecked()
        self.state.auto_discard_short = self.cb_auto_discard.isChecked()
        new_target_eps = int(self.sb_target_eps.value())
        new_target_secs = int(self.sb_target_secs.value())
        if self.state.auto_discard_short and new_target_secs < 3:
            QMessageBox.warning(
                self, "配置冲突",
                f"target_seconds={new_target_secs}s 小于自动丢弃阈值 3s，所有 episode 都会被丢弃。",
            )
        self.state.target_episodes = new_target_eps
        self.state.target_episode_seconds = new_target_secs
        self.state.auto_finalize_on_close = self.cb_auto_finalize.isChecked()

        self.state.fps_default = new_fps
        self.state.can_channel = new_can
        self.state.cam_mapping_file = new_cam_file
        if new_backend != old_backend:
            self.state.hardware_backend = new_backend
        new_collect = (
            self.cmb_collect_mode.currentData() or DEFAULTS["collect_mode"],
            self.cmb_collect_profile.currentData() or DEFAULTS["collect_profile"],
        )
        old_collect = getattr(self, "_loaded_collect", new_collect)
        self.state.collect_mode, self.state.collect_profile = new_collect

        self.state.theme = new_theme
        new_lang = self.cmb_lang.currentData() or "zh"
        self.state.language = new_lang
        self.state.show_details_default = self.cb_details.isChecked()

        try:
            self.state.save()
        except Exception as e:
            QMessageBox.warning(self, "保存失败", repr(e))
            return

        self.state.config_changed.emit({
            "fps_default": self.state.fps_default,
            "dataset_dir": str(self.state.dataset_dir) if self.state.dataset_dir else None,
            "task": self.state.task,
            "cam_mapping_file": self.state.cam_mapping_file,
            "can_channel": self.state.can_channel,
            "recording_warn_low_fps": self.state.recording_warn_low_fps,
            "auto_discard_short": self.state.auto_discard_short,
            "theme": self.state.theme,
            "language": self.state.language,
            "show_details_default": self.state.show_details_default,
            "target_episodes": self.state.target_episodes,
            "target_episode_seconds": self.state.target_episode_seconds,
            "auto_finalize_on_close": self.state.auto_finalize_on_close,
            "collect_mode": self.state.collect_mode,
            "collect_profile": self.state.collect_profile,
        })

        if theme_changed:
            try:
                from PyQt6.QtWidgets import QApplication
                from nero_data_ui.app.theme import apply_theme
                apply_theme(QApplication.instance(), self.state.theme)
            except Exception as e:
                print(f"[theme apply] {e!r}")

        needs_restart = []
        if new_can != old_can:
            needs_restart.append(f"CAN channel ({old_can} → {new_can})")
        if new_cam_file != old_cam_file:
            needs_restart.append("相机映射文件")
        if new_backend != old_backend:
            _env_note = (
                f"；注意环境变量 NERO_UI_BACKEND={backend_select.env_backend()} 优先"
                if backend_select.env_backend() else ""
            )
            needs_restart.append(f"硬件后端 ({old_backend} → {new_backend}){_env_note}")
            self._loaded_backend = new_backend
        if new_collect != old_collect:
            needs_restart.append(
                f"采集模式 / profile ({old_collect[0]}/{old_collect[1]} → {new_collect[0]}/{new_collect[1]})"
            )
            self._loaded_collect = new_collect

        lang_changed = (self.state.language != old_lang)
        if lang_changed:
            QMessageBox.information(
                self,
                tr("dlg.title.lang_changed", "Language changed"),
                tr("dlg.msg.lang_changed",
                   "Language preference saved.\n\n"
                   "Please close (ESC or X) and restart the UI for it to take effect."),
            )

        if needs_restart:
            QMessageBox.information(
                self, "提示",
                "以下高级设置已保存，需重启 UI 生效:\n\n  - "
                + "\n  - ".join(needs_restart)
                + "\n\n其它修改已立即生效。",
            )
            self.status_banner.setText("已保存（部分高级设置需重启 UI 生效）")
        elif not lang_changed:
            self.status_banner.setStyleSheet(f"color: {COLORS['ok']}; font-weight: 600;")
            self.status_banner.setText("✓ 配置已保存并生效")

    def _reset_defaults(self):
        ans = QMessageBox.question(self, "确认", "重置所有设置为默认值？（尚未保存）")
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.sb_fps.setValue(DEFAULTS["fps_default"])
        self.le_dataset.setText(DEFAULTS["dataset_dir"])
        self.le_task.setText(DEFAULTS["task"])
        self.le_cam_map.setText(DEFAULTS["cam_mapping_file"])
        self.le_can.setText(DEFAULTS["can_channel"])
        self.cb_warn_low.setChecked(DEFAULTS["recording_warn_low_fps"])
        self.cb_auto_discard.setChecked(DEFAULTS["auto_discard_short"])
        self.cmb_theme.setCurrentText(DEFAULTS["theme"])
        idx = self.cmb_lang.findData(DEFAULTS["language"])
        if idx >= 0:
            self.cmb_lang.setCurrentIndex(idx)
        self.cb_details.setChecked(DEFAULTS["show_details_default"])
        self.sb_target_eps.setValue(DEFAULTS["target_episodes"])
        self.sb_target_secs.setValue(DEFAULTS["target_episode_seconds"])
        self.cb_auto_finalize.setChecked(DEFAULTS["auto_finalize_on_close"])
        _bi = self.cmb_backend.findData(DEFAULTS["hardware_backend"])
        if _bi >= 0:
            self.cmb_backend.setCurrentIndex(_bi)
        self.cmb_collect_mode.setCurrentIndex(max(0, self.cmb_collect_mode.findData(DEFAULTS["collect_mode"])))
        self.cmb_collect_profile.setCurrentIndex(max(0, self.cmb_collect_profile.findData(DEFAULTS["collect_profile"])))

    def _browse_dataset_dir(self):
        raw_root = DATA_ROOT / "raw"
        start_dir = raw_root if raw_root.exists() else DATA_ROOT
        d = QFileDialog.getExistingDirectory(self, "选择 dataset 输出目录", str(start_dir))
        if d:
            self.le_dataset.setText(d)

    def _browse_cam_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择 cam_mapping.json", str(DATA_ROOT), "JSON (*.json)"
        )
        if f:
            self.le_cam_map.setText(f)
