"""Settings tab — 3 折叠 group: Capture defaults / Recording behavior / UI.

读 AppState 当前值填表;Apply 写回 AppState + save() + emit config_changed.
"""
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLineEdit, QSpinBox,
    QCheckBox, QComboBox, QPushButton, QFileDialog, QLabel, QMessageBox,
)

from nero_data_ui.app.state import get_app_state
from nero_data_ui.app.i18n import tr
from nero_data_ui.app.paths import CAM_MAPPING_FILE, DATA_ROOT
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
    # B5: 进度反馈目标
    "target_episodes": 30,
    "target_episode_seconds": 15,
    "auto_finalize_on_close": False,
    # Plan3 T8: 硬件后端 (legacy / realstack), 默认 = 打包默认 (源码 / 旧 exe → legacy)
    "hardware_backend": backend_select.build_default(),
    # 2026-11-10: realstack 后端采集模式 (默认软件遥操) + software_teleop 的 realstack profile
    "collect_mode": "software_teleop",
    "collect_profile": "collect_software_fast",
}

COLLECT_MODE_ITEMS = (
    ("software_teleop  (主臂单独 USB-CAN, PC 转发; 从臂使能会动)", "software_teleop"),
    ("firmware_linkage  (旧接线: 主从共总线固件联动, 只读)", "firmware_linkage"),
)
COLLECT_PROFILE_ITEMS = (
    ("collect_software_fast  (100 Hz 环 + streaming_js, 推荐)", "collect_software_fast"),
    ("collect_software  (30 Hz movej)", "collect_software"),
)


class SettingsTab(QWidget):
    def __init__(self, recorder=None):
        super().__init__()
        self.state = get_app_state()
        # A4: 持 recorder 引用用来判断 fps SpinBox 是否可改(已建 _recorder 时禁掉,
        # 因为 LeRobot mp4 timebase 已锁定)。允许为 None,旧调用方/测试不强依赖。
        self.recorder = recorder

        # --- Capture defaults ---
        cap_form = QFormLayout()
        self.sb_fps = QSpinBox()
        self.sb_fps.setRange(5, 60)
        self.le_dataset = QLineEdit()
        self.btn_browse_ds = QPushButton("📂")
        self.btn_browse_ds.setMaximumWidth(36)
        self.btn_browse_ds.clicked.connect(self._browse_dataset_dir)
        ds_row = QHBoxLayout()
        ds_row.setContentsMargins(0, 0, 0, 0)
        ds_row.addWidget(self.le_dataset, 1)
        ds_row.addWidget(self.btn_browse_ds)
        ds_wrap = QWidget()
        ds_wrap.setLayout(ds_row)

        self.le_task = QLineEdit()
        self.le_cam_map = QLineEdit()
        btn_browse_cam = QPushButton("📂")
        btn_browse_cam.setMaximumWidth(36)
        btn_browse_cam.clicked.connect(self._browse_cam_file)
        cam_row = QHBoxLayout()
        cam_row.setContentsMargins(0, 0, 0, 0)
        cam_row.addWidget(self.le_cam_map, 1)
        cam_row.addWidget(btn_browse_cam)
        cam_wrap = QWidget()
        cam_wrap.setLayout(cam_row)

        self.le_can = QLineEdit()
        cap_form.addRow("FPS default", self.sb_fps)
        cap_form.addRow("Dataset dir", ds_wrap)
        cap_form.addRow("Task description", self.le_task)
        cap_form.addRow("Cam mapping file", cam_wrap)
        cap_form.addRow("CAN channel", self.le_can)
        # Plan3 T8: 硬件后端选择, 写入 config.json 的 hardware_backend, 重启 UI 生效
        # (环境变量 NERO_UI_BACKEND 优先于本设置)
        self.cmb_backend = QComboBox()
        self.cmb_backend.addItem("legacy (旧采集路径)", backend_select.LEGACY)
        self.cmb_backend.addItem("realstack", backend_select.REALSTACK)
        self.cmb_backend.setToolTip(
            "硬件后端: legacy = 旧 HardwareManager / RecorderController; realstack = realstack 硬件层 + 写盘器。\n"
            "重启 UI 生效; 环境变量 NERO_UI_BACKEND 优先于本设置。"
        )
        cap_form.addRow("Hardware backend", self.cmb_backend)
        # 2026-11-10: realstack 后端采集模式 (重启 UI 生效; legacy 后端忽略)
        self.cmb_collect_mode = QComboBox()
        for _label, _val in COLLECT_MODE_ITEMS:
            self.cmb_collect_mode.addItem(_label, _val)
        self.cmb_collect_mode.setToolTip(
            "只对 realstack 后端生效, 重启 UI 生效。\n"
            "software_teleop (默认): 主臂接单独 USB-CAN, 连接时从臂被使能 + 慢速对齐到主臂, 之后 PC 每拍把主臂读数经安全链转发;\n"
            "  左下角有 HOLD (H) / 恢复 (G) 按钮。\n"
            "firmware_linkage: 旧接线 (主臂与从臂同一根 CAN = 固件联动), UI 只读不使能。")
        cap_form.addRow("Collect mode (realstack)", self.cmb_collect_mode)
        self.cmb_collect_profile = QComboBox()
        for _label, _val in COLLECT_PROFILE_ITEMS:
            self.cmb_collect_profile.addItem(_label, _val)
        self.cmb_collect_profile.setToolTip("software_teleop 用的 realstack profile (realstack/profiles/*.yaml), 重启 UI 生效。")
        cap_form.addRow("Teleop profile", self.cmb_collect_profile)

        sec_cap = CollapsibleSection("Capture defaults", expanded=True)
        sec_cap.set_content_layout(cap_form)

        # --- Recording behavior ---
        rec_form = QFormLayout()
        self.cb_warn_low = QCheckBox("Warn on low fps (< 25)")
        self.cb_auto_discard = QCheckBox("Auto-discard short episode (< 3s)")
        # B5: 进度目标 — header 的 "Saved N/M • This ep Xs/Ys" 全从这里取
        self.sb_target_eps = QSpinBox()
        self.sb_target_eps.setRange(1, 200)
        self.sb_target_eps.setSuffix(" ep")
        self.sb_target_eps.setToolTip(
            "本批要采的 episode 总数。LiveView header 显示 Saved: N/M。"
        )
        self.sb_target_secs = QSpinBox()
        self.sb_target_secs.setRange(5, 120)
        self.sb_target_secs.setSuffix(" s")
        self.sb_target_secs.setToolTip(
            "每条 episode 的期望时长(秒)。LiveView 进度条以此为满刻度。"
        )
        rec_form.addRow(self.cb_warn_low)
        rec_form.addRow(self.cb_auto_discard)
        rec_form.addRow("Target episodes", self.sb_target_eps)
        rec_form.addRow("Target seconds per ep", self.sb_target_secs)
        # 关 UI 时自动 Finalize stats.json(默认 True - 推荐)
        self.cb_auto_finalize = QCheckBox("关 UI 时自动 Finalize stats.json (推荐 ✅)")
        self.cb_auto_finalize.setToolTip(
            "关闭 UI 时是否自动算 meta/stats.json (训练前必须)"
        )
        rec_form.addRow(self.cb_auto_finalize)

        sec_rec = CollapsibleSection("Recording behavior", expanded=True)
        sec_rec.set_content_layout(rec_form)

        # --- UI ---
        ui_form = QFormLayout()
        self.cmb_theme = QComboBox()
        self.cmb_theme.addItems(["dark", "light"])
        self.cmb_lang = QComboBox()
        # 显示"中文 (zh)" / "English (en)",userData 是 "zh"/"en"
        # _load_from_state 通过 findData 选中;_apply 用 currentData 取
        self.cmb_lang.addItem("中文 (zh)", "zh")
        self.cmb_lang.addItem("English (en)", "en")
        self.cb_details = QCheckBox("Show details panel by default")
        ui_form.addRow("Theme", self.cmb_theme)
        ui_form.addRow("Language", self.cmb_lang)
        ui_form.addRow(self.cb_details)

        sec_ui = CollapsibleSection("UI", expanded=True)
        sec_ui.set_content_layout(ui_form)

        # --- Buttons ---
        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton("💾 Apply")
        self.btn_reset = QPushButton("↩ Reset to defaults")
        self.btn_apply.clicked.connect(self._apply)
        self.btn_reset.clicked.connect(self._reset_defaults)
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_reset)
        btn_row.addStretch(1)

        self.hint_label = QLabel(
            "提示:fps / CAN channel / cam mapping 等需要 reconnect 硬件才完全生效;"
            "theme 切换立即生效."
        )
        self.hint_label.setStyleSheet("color: #888;")
        self.hint_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(sec_cap)
        layout.addWidget(sec_rec)
        layout.addWidget(sec_ui)
        layout.addLayout(btn_row)
        layout.addWidget(self.hint_label)
        layout.addStretch(1)

        self._load_from_state()

        # P1-2: 录制中改 dataset_dir / task 会写盘到 AppState,但 recorder.set_dataset
        # 在非 IDLE 状态会被 reject,撕裂(配置说"已切",recorder 还在写老目录)。
        # 这里订阅 recorder.state_changed,RECORDING/PAUSED/SAVING/SAVE_FAILED 时禁用
        # dataset / task 输入控件 + 改 tooltip 解释。
        # 进入 IDLE / FAILED 解禁也走这条路径(SAVE_FAILED 我们也禁,因为它本质是
        # "有 unsaved buffer";set_dataset 在 SAVE_FAILED 会被 reject 一样撕裂)。
        if self.recorder is not None:
            try:
                self.recorder.state_changed.connect(self._on_recorder_state_changed)
                self._refresh_dataset_task_enabled(self.recorder.state())
            except Exception as e:
                print(f"[SettingsTab subscribe recorder.state_changed] {e!r}")

    # ---- 生命周期 ----

    def on_enter(self):
        self._load_from_state()
        # A4: 每次进 Settings tab 都根据当前 recorder 状态决定 fps SpinBox 是否可改。
        # 拿 main_window 上的 recorder 实例(通过 QApplication 找)。
        self._refresh_fps_enabled()
        # P1-2: 进 tab 时也按当前 recorder 状态刷新 dataset/task 禁用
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
        # cam_mapping_file 在 AppState 默认是 None,fall back 到 DEFAULTS
        self.le_cam_map.setText(
            getattr(self.state, "cam_mapping_file", None)
            or DEFAULTS["cam_mapping_file"]
        )
        self.le_can.setText(str(self.state.can_channel))
        # Plan3 T8 (ruling P3-R5): 显示当前生效的后端 (环境变量 > exe 身份 > config > legacy);
        # exe / 环境变量下本设置不生效 → 只读并说明
        self._loaded_backend = (backend_select.env_backend()
                                or backend_select.frozen_backend()
                                or getattr(self.state, "hardware_backend", None)
                                or backend_select.build_default())   # 源码运行默认 realstack (11-11)
        _bi = self.cmb_backend.findData(self._loaded_backend)
        self.cmb_backend.setCurrentIndex(_bi if _bi >= 0 else 0)
        if backend_select.config_applies():
            self.cmb_backend.setEnabled(True)
            self.cmb_backend.setToolTip("源码运行时生效: 写入 config.json 的 hardware_backend, 重启 UI 生效。")
        else:
            self.cmb_backend.setEnabled(False)
            _why = (f"环境变量 NERO_UI_BACKEND={backend_select.env_backend()}" if backend_select.env_backend()
                    else f"本 exe 固定为 {backend_select.frozen_backend()} 后端")
            self.cmb_backend.setToolTip(f"{_why}; 本设置只对源码运行 (python -m nero_data_ui) 生效。")
        _mi = self.cmb_collect_mode.findData(getattr(self.state, "collect_mode", None) or DEFAULTS["collect_mode"])
        self.cmb_collect_mode.setCurrentIndex(_mi if _mi >= 0 else 0)
        _pi = self.cmb_collect_profile.findData(getattr(self.state, "collect_profile", None)
                                                or DEFAULTS["collect_profile"])
        self.cmb_collect_profile.setCurrentIndex(_pi if _pi >= 0 else 0)
        self._loaded_collect = (self.cmb_collect_mode.currentData(), self.cmb_collect_profile.currentData())
        self.cb_warn_low.setChecked(bool(self.state.recording_warn_low_fps))
        self.cb_auto_discard.setChecked(bool(self.state.auto_discard_short))
        # B5: 进度目标(老 config.json 没字段 → AppState.load 已 fallback 默认)
        self.sb_target_eps.setValue(int(getattr(self.state, "target_episodes", 30)))
        self.sb_target_secs.setValue(int(getattr(self.state, "target_episode_seconds", 15)))
        self.cb_auto_finalize.setChecked(bool(getattr(self.state, "auto_finalize_on_close", False)))
        self.cmb_theme.setCurrentText(self.state.theme)
        # language: ComboBox 用 userData 存 zh/en;_apply 通过 currentData() 取
        idx = self.cmb_lang.findData(self.state.language)
        if idx < 0:
            idx = 0   # fallback 到 zh(第一个)
        self.cmb_lang.setCurrentIndex(idx)
        # show_details_default 同样为可选字段
        self.cb_details.setChecked(bool(getattr(self.state, "show_details_default", False)))

    def _on_recorder_state_changed(self, st):
        """P1-2: recorder 状态变化 → 重算 dataset/task 控件可用性。"""
        self._refresh_dataset_task_enabled(st)

    def _refresh_dataset_task_enabled(self, st):
        """录制中(RECORDING/PAUSED/SAVING/SAVE_FAILED)禁用 dataset_dir / task 输入。

        recorder.set_dataset 在非 IDLE 时会被 reject — 让 UI 写盘但 recorder
        不切实际是撕裂的(老 dataset 还在写,但 config.json 说切了)。
        IDLE 解禁。
        """
        if st == RecState.IDLE:
            enabled = True
            tt = ""
        else:
            enabled = False
            tt = (
                f"当前状态 {getattr(st, 'name', st)}:正在录制 / 有未保存的 buffer,\n"
                "切换 dataset / task 会被 recorder 拒绝。\n"
                "请先 SAVE / DISCARD 当前 episode 后再改。"
            )
        self.le_dataset.setEnabled(enabled)
        self.btn_browse_ds.setEnabled(enabled)
        self.le_task.setEnabled(enabled)
        for w in (self.le_dataset, self.btn_browse_ds, self.le_task):
            w.setToolTip(tt)

    def _refresh_fps_enabled(self):
        """A4: 已建 _recorder 时禁掉 fps SpinBox + 给 tooltip。
        LeRobot mp4 timebase 与 info.json.fps 在 _recorder 建好那一刻就锁定,
        Apply 新 fps 也不会重建(set_fps 内部已挡)→ 直接禁掉避免误导。
        切到新 dataset_dir 会让 recorder.set_dataset 清掉 _recorder,届时 fps 才能改。
        """
        has_recorder = (self.recorder is not None
                        and getattr(self.recorder, "_recorder", None) is not None)
        if has_recorder:
            self.sb_fps.setEnabled(False)
            self.sb_fps.setToolTip(
                "当前 dataset 已建 LeRobotRecorder,fps 与 mp4 timebase 已锁。\n"
                "需先切到新 dataset 目录(Settings 改 Dataset dir 或 LiveView fallback)才能改 fps。"
            )
        else:
            self.sb_fps.setEnabled(True)
            self.sb_fps.setToolTip(
                "录制 / 训练 fps。IDLE 且未建 recorder 时改即时生效;\n"
                "已开始过录制需切到新 dataset 目录才生效。"
            )

    def _apply(self):
        # B1 follow-up: 非 IDLE 时若用户偷偷改了 dataset/task 文本就 Apply,
        # state 会写新值但 recorder.set_dataset 在非 IDLE 早退,造成撕裂
        # (state 说切了、recorder 还在写老 dataset_dir)。直接拦住。
        if self.recorder is not None and self.recorder.state() != RecState.IDLE:
            cur_ds = str(self.state.dataset_dir) if self.state.dataset_dir else ""
            cur_task = self.state.task or ""
            ds_changed = self.le_dataset.text().strip() != cur_ds
            task_changed = self.le_task.text() != cur_task
            if ds_changed or task_changed:
                QMessageBox.warning(
                    self, "录制中无法切换",
                    "当前不在 IDLE 状态,无法切换 dataset / task。\n请先 SAVE 或 DISCARD 当前 episode。",
                )
                # 把控件值回滚到 state 当前值
                self.le_dataset.setText(cur_ds)
                self.le_task.setText(cur_task)
                return

        # 记录修改前的"需重启"字段,用来判断是否要提示
        old_fps = int(self.state.fps_default)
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
        new_backend = self.cmb_backend.currentData() or backend_select.build_default()   # Plan3 T8
        old_backend = getattr(self, "_loaded_backend", new_backend)
        if not self.cmb_backend.isEnabled():   # exe / 环境变量下只读: 不写 config
            new_backend = old_backend
        theme_changed = (new_theme != self.state.theme)

        # ----- 写入 AppState -----
        # task / dataset:走 setter 触发 task_changed / dataset_changed
        if new_task != self.state.task:
            self.state.set_task(new_task)
        # B7: 之前 new_ds is None 时直接赋值不 emit,recorder 还在写老目录。
        # 现在 set_dataset 接受 None,统一走 setter 让 main_window 通知 recorder。
        if new_ds != self.state.dataset_dir:
            self.state.set_dataset(new_ds)

        # 立刻生效字段(下次录制读 self.state.xxx)
        self.state.recording_warn_low_fps = self.cb_warn_low.isChecked()
        self.state.auto_discard_short = self.cb_auto_discard.isChecked()
        # B5: 进度目标(LiveView header 每 tick 读;Apply 后立即生效)
        new_target_eps = int(self.sb_target_eps.value())
        new_target_secs = int(self.sb_target_secs.value())
        # 校验:auto_discard_short 阈值 3s 与 target_secs < 3 冲突 → 警告但不阻止
        if self.state.auto_discard_short and new_target_secs < 3:
            QMessageBox.warning(
                self, "配置冲突",
                f"target_seconds={new_target_secs}s 小于 auto_discard_short 阈值 3s,"
                f"所有 ep 都会被自动丢弃。请关掉 Auto-discard 或调大 target_seconds。"
            )
        self.state.target_episodes = new_target_eps
        self.state.target_episode_seconds = new_target_secs
        self.state.auto_finalize_on_close = self.cb_auto_finalize.isChecked()

        # 需重启字段(已经在跑的 HardwareManager / RecorderController 抓不到)
        self.state.fps_default = new_fps
        self.state.can_channel = new_can
        self.state.cam_mapping_file = new_cam_file
        if new_backend != old_backend:   # Plan3 T8: 只在用户改了才写 config (重启生效)
            self.state.hardware_backend = new_backend
        new_collect = (self.cmb_collect_mode.currentData() or DEFAULTS["collect_mode"],
                       self.cmb_collect_profile.currentData() or DEFAULTS["collect_profile"])
        old_collect = getattr(self, "_loaded_collect", new_collect)
        self.state.collect_mode, self.state.collect_profile = new_collect

        # UI
        self.state.theme = new_theme
        # language: 从 currentData() 取(zh / en),而非 currentText()(那是 "中文 (zh)")
        new_lang = self.cmb_lang.currentData() or "zh"
        self.state.language = new_lang
        self.state.show_details_default = self.cb_details.isChecked()

        try:
            self.state.save()
        except Exception as e:
            QMessageBox.warning(self, "保存失败", repr(e))
            return

        # emit config_changed 让其他模块响应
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

        # theme 即时生效
        if theme_changed:
            try:
                from PyQt6.QtWidgets import QApplication
                from nero_data_ui.app.theme import apply_theme
                apply_theme(QApplication.instance(), self.state.theme)
            except Exception as e:
                print(f"[theme apply] {e!r}")

        # 区分提示:有需重启字段被改才弹"需重启"
        # fps 不再列入(MainWindow 监听 config_changed 调 recorder.set_fps,IDLE 时即时生效)
        needs_restart = []
        if new_can != old_can:
            needs_restart.append(f"CAN channel({old_can} → {new_can})")
        if new_cam_file != old_cam_file:
            needs_restart.append(f"cam mapping file")
        if new_backend != old_backend:
            _env_note = (f"; 注意环境变量 NERO_UI_BACKEND={backend_select.env_backend()} 优先"
                         if backend_select.env_backend() else "")
            needs_restart.append(f"硬件后端({old_backend} → {new_backend}){_env_note}")
            self._loaded_backend = new_backend
        if new_collect != old_collect:
            needs_restart.append(f"采集模式 / profile({old_collect[0]}/{old_collect[1]} → {new_collect[0]}/{new_collect[1]})")
            self._loaded_collect = new_collect

        # 语言切换 — 走单独路径弹"重启 UI 才生效"对话框(主要 widget 都在 __init__
        # 用 tr() 取值,运行时不重新读 i18n 模块)。先把 needs_restart 信息合并掉
        # 避免两个弹窗叠
        lang_changed = (self.state.language != old_lang)
        if lang_changed:
            QMessageBox.information(
                self,
                tr("dlg.title.lang_changed", "Language changed"),
                tr("dlg.msg.lang_changed",
                   "Language preference saved.\n\n"
                   "Please close (ESC or X) and restart the UI for it to take effect.\n"
                   "The current session will keep using the previous language."),
            )

        if needs_restart:
            QMessageBox.information(
                self, "提示",
                "以下设置已保存,但需要 **重启 UI** 才能生效(HardwareManager 已在运行):\n\n  - "
                + "\n  - ".join(needs_restart)
                + "\n\n其它修改(theme / task / dataset / 录制行为)已立刻生效."
            )
        elif not lang_changed:
            QMessageBox.information(
                self, "已应用",
                "配置已保存到 config.json,所有修改立刻生效."
            )

    def _reset_defaults(self):
        ans = QMessageBox.question(
            self, "确认", "重置所有设置为默认值?(尚未 Apply)"
        )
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
        # language combo: findData zh/en 而非 setCurrentText("zh")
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
        d = QFileDialog.getExistingDirectory(self, "选择 dataset 默认目录", str(DATA_ROOT))
        if d:
            self.le_dataset.setText(d)

    def _browse_cam_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "选择 cam_mapping.json", str(DATA_ROOT), "JSON (*.json)"
        )
        if f:
            self.le_cam_map.setText(f)
