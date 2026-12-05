# nero_data_ui/modules/capture/live_view.py
"""Live View tab: 内联会话配置 + 双相机预览 + 极简录制控制 (Space 开始/停止保存, Backspace 丢弃)."""
from pathlib import Path
import time
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QProgressBar,
    QFrame, QLineEdit, QFileDialog,
)
from nero_data_ui.app.theme import COLORS
from nero_data_ui.app.i18n import tr
from nero_data_ui.app.paths import DATA_ROOT, ensure_data_root
from nero_data_ui.controllers.hardware_manager import HardwareManager
from nero_data_ui.controllers.recorder_controller import RecorderController, RecState
from nero_data_ui.widgets.camera_view import CameraView
from nero_data_ui.widgets.collapsible import CollapsibleSection


def _state_badge_text(st: RecState) -> tuple[str, str, str | None]:
    if st == RecState.IDLE:
        return (tr("rec.badge.idle", "待机"), COLORS["muted"], None)
    if st == RecState.RECORDING:
        return (tr("rec.badge.recording", "● 录制中"),
                COLORS["btn_rec_fg"], COLORS["btn_rec_bg"])
    if st == RecState.PAUSED:
        return (tr("rec.badge.paused", "⏸ 已暂停"),
                COLORS["btn_paused_fg"], COLORS["btn_paused_bg"])
    if st == RecState.SAVING:
        return (tr("rec.badge.saving", "保存中"),
                COLORS["btn_saving_fg"], COLORS["saving"])
    if st == RecState.SAVE_FAILED:
        return (tr("rec.badge.failed", "⚠ 保存失败"),
                COLORS["btn_failed_fg"], COLORS["save_failed_bg"])
    return ("?", COLORS["muted"], None)


def _btn_qss(bg: str, fg: str, border: str | None = None) -> str:
    border_decl = f"border: 1px solid {border};" if border else f"border: 1px solid {bg};"
    return (
        f"QPushButton {{ background: {bg}; color: {fg}; {border_decl} "
        f"padding: 8px 16px; border-radius: 7px; font-weight: 600; font-size: 14px; }}"
        f"QPushButton:hover {{ background: {bg}; color: {fg}; border: 1px solid #ffffff; }}"
        f"QPushButton:disabled {{ background: {COLORS['surface']}; color: {COLORS['muted']}; "
        f"border: 1px solid {COLORS['border']}; }}"
    )


def _short_dataset_path(p: Path | None) -> str:
    if p is None:
        return ""
    try:
        rel = p.resolve().relative_to(DATA_ROOT.resolve())
        return str(rel).replace("\\", "/")
    except Exception:
        parts = p.parts
        if len(parts) >= 2:
            return "/".join(parts[-2:])
        return str(p)


class LiveViewTab(QWidget):
    def __init__(self, hw: HardwareManager, recorder: RecorderController):
        super().__init__()
        self.hw = hw
        self.recorder = recorder

        from nero_data_ui.app.state import get_app_state
        self._state = get_app_state()

        # ── 1. 内联会话栏（目录 / 任务 / 格式徽章） ─────────────────────
        session_card = QFrame()
        session_card.setObjectName("sessionCard")
        s_lay = QHBoxLayout(session_card)
        s_lay.setContentsMargins(12, 8, 12, 8)
        s_lay.setSpacing(10)

        lbl_dir = QLabel("输出目录")
        lbl_dir.setObjectName("mutedText")
        self.le_dataset_dir = QLineEdit()
        self.le_dataset_dir.setReadOnly(True)
        self.le_dataset_dir.setPlaceholderText("点击右侧选择批次目录（如 raw/socket/v1）")
        self.le_dataset_dir.setMinimumWidth(180)
        self.btn_pick_dir = QPushButton("选择目录")
        self.btn_pick_dir.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_pick_dir.clicked.connect(self._on_pick_dataset_dir)
        self.btn_new_batch = QPushButton("新建批次")
        self.btn_new_batch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_new_batch.setToolTip("在 raw/ 下快速新建一个采集批次目录（如 socket/v2）")
        self.btn_new_batch.clicked.connect(self._on_new_batch)

        lbl_task = QLabel("任务")
        lbl_task.setObjectName("mutedText")
        self.le_task = QLineEdit()
        self.le_task.setPlaceholderText("输入任务描述（回车确认）")
        self.le_task.editingFinished.connect(self._on_task_edited)
        self.le_task.returnPressed.connect(self._on_task_return)

        writer_name = getattr(self.recorder, "writer_name", "lerobot16")
        fmt_text = "B 格式 · agilex_raw8" if writer_name == "agilex_raw8" else "LeRobot"
        self.format_badge = QLabel(fmt_text)
        self.format_badge.setObjectName("pillBadge")

        s_lay.addWidget(lbl_dir)
        s_lay.addWidget(self.le_dataset_dir, 2)
        s_lay.addWidget(self.btn_pick_dir)
        s_lay.addWidget(self.btn_new_batch)
        s_lay.addSpacing(6)
        s_lay.addWidget(lbl_task)
        s_lay.addWidget(self.le_task, 3)
        s_lay.addWidget(self.format_badge)

        # ── 2. 录制状态与进度条 ────────────────────────────────────────
        self.header_label = QLabel("")
        self.header_label.setTextFormat(Qt.TextFormat.RichText)
        self.header_label.setStyleSheet("font-size: 13px;")

        self.progress_label = QLabel("")
        self.progress_label.setTextFormat(Qt.TextFormat.RichText)
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.toast_label = QLabel("")
        self.toast_label.setVisible(False)
        self.toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(lambda: self.toast_label.setVisible(False))

        self.btn_undo_last = QPushButton("↩ 删除刚存")
        self.btn_undo_last.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_undo_last.setVisible(False)
        self.btn_undo_last.setToolTip("删掉刚才保存的那一条 episode（手滑录坏时立刻撤销）")
        self.btn_undo_last.clicked.connect(self._on_undo_last_saved)
        self._last_saved_ep_idx: int | None = None

        status_row = QHBoxLayout()
        status_row.setContentsMargins(2, 0, 2, 0)
        status_row.setSpacing(10)
        status_row.addWidget(self.header_label, 1)
        status_row.addWidget(self.toast_label)
        status_row.addWidget(self.btn_undo_last)
        status_row.addWidget(self.progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setVisible(False)

        # ── 3. 双路相机画面 ────────────────────────────────────────────
        self.cam_wrist = CameraView("WRIST")
        self.cam_high = CameraView("HIGH")
        self.cam_wrist.clear_preview("点左下角「预览相机」先看画面\n或点「连接硬件」开始遥操采集")
        self.cam_high.clear_preview("点左下角「预览相机」先看画面\n或点「连接硬件」开始遥操采集")
        self._preview_cams: dict = {}
        cam_row = QHBoxLayout()
        cam_row.setSpacing(10)
        cam_row.addWidget(self.cam_wrist, 1)
        cam_row.addWidget(self.cam_high, 1)

        # ── 4. 录制控制按钮行 ──────────────────────────────────────────
        self.btn_start = QPushButton(tr("rec.start", "● 开始录制  [SPACE]"))
        self.btn_save = QPushButton(tr("rec.save", "保存  [S]"))
        self.btn_discard = QPushButton(tr("rec.discard", "丢弃  [BKSP]"))
        for b in (self.btn_start, self.btn_save, self.btn_discard):
            b.setMinimumHeight(42)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addWidget(self.btn_start, 3)
        btn_row.addWidget(self.btn_save, 1)
        btn_row.addWidget(self.btn_discard, 1)
        self.btn_start.clicked.connect(self.toggle_recording)
        self.btn_save.clicked.connect(self.save_episode)
        self.btn_discard.clicked.connect(self.discard_episode)

        # ── 5. 折叠关节数值 ────────────────────────────────────────────
        _details_expanded = bool(self._state.show_details_default)
        self.details = CollapsibleSection("关节遥测 (Leader / Follower / Diff)", expanded=_details_expanded)
        details_layout = QHBoxLayout()
        details_layout.setContentsMargins(10, 6, 10, 6)
        self.leader_label = QLabel("Leader: -")
        self.follow_label = QLabel("Follow: -")
        self.diff_label = QLabel("Diff: -")
        mono = "font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace; font-size: 11px;"
        self.leader_label.setStyleSheet(mono + f"color: {COLORS['mono_cyan']};")
        self.follow_label.setStyleSheet(mono + f"color: {COLORS['mono_green']};")
        self.diff_label.setStyleSheet(mono + f"color: {COLORS['mono_yellow']};")
        details_layout.addWidget(self.leader_label, 1)
        details_layout.addWidget(self.follow_label, 1)
        details_layout.addWidget(self.diff_label, 1)
        self.details.set_content_layout(details_layout)

        # ── 主布局 ─────────────────────────────────────────────────────
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        layout.addWidget(session_card)
        layout.addLayout(status_row)
        layout.addWidget(self.progress_bar)
        layout.addLayout(cam_row, 1)
        layout.addLayout(btn_row)
        layout.addWidget(self.details)

        # 10Hz 预览 tick
        self.UI_TICK_HZ = 10
        self.timer = QTimer()
        self.timer.setInterval(int(1000 / self.UI_TICK_HZ))
        self.timer.timeout.connect(self._tick)

        self.STALE_THRESHOLD_TICKS = 10
        self._last_wrist_idx = -1
        self._last_high_idx = -1
        self._stale_ticks_w = 0
        self._stale_ticks_h = 0
        self._stall_emitted_w = False
        self._stall_emitted_h = False

        self._actual_fps = 0.0
        self._rec_state = RecState.IDLE
        self.recorder.state_changed.connect(self._on_rec_state)
        self.recorder.actual_fps_changed.connect(self._update_header_fps)
        self.recorder.episode_saved.connect(self._on_episode_saved)
        self.recorder.save_failed.connect(self._on_recorder_failed)
        if hasattr(self.recorder, "info_message"):
            self.recorder.info_message.connect(self._on_recorder_info)
        self.recorder.cannot_start_in_failed_state.connect(self._on_cannot_start_failed)
        self.recorder.low_fps_warning.connect(self._on_low_fps)
        self.recorder.cam_stalled.connect(self._on_cam_stalled)
        self.hw.can_disconnected.connect(self._on_hw_can_disconnected)
        self.recorder.auto_paused.connect(self._on_auto_paused)

        self._state.task_changed.connect(lambda _t: self._sync_session_bar())
        self._state.dataset_changed.connect(lambda _p: self._sync_session_bar())
        self._state.config_changed.connect(lambda _c: self._update_header())

        self._low_fps_warned: bool = False
        self._ep_max_diff: float = 0.0

        self._sync_session_bar()
        self._update_button_states()
        self._update_header()

        self._header_refresh_timer = QTimer(self)
        self._header_refresh_timer.setInterval(1000)
        self._header_refresh_timer.timeout.connect(self._update_header)
        self._header_refresh_timer.start()

    # ── lifecycle ─────────────────────────────────
    def start(self):
        self.timer.start()

    def stop(self):
        self.timer.stop()

    # ── 内联会话栏 ────────────────────────────────
    def _sync_session_bar(self):
        ds = self._state.dataset_dir
        self.le_dataset_dir.setText(_short_dataset_path(ds))
        self.le_dataset_dir.setToolTip(str(ds) if ds else "未选择输出目录")
        task = self._state.task or ""
        if self.le_task.text() != task and not self.le_task.hasFocus():
            self.le_task.setText(task)
        writer_name = getattr(self.recorder, "writer_name", "lerobot16")
        self.format_badge.setText("B 格式 · agilex_raw8" if writer_name == "agilex_raw8" else "LeRobot")
        self._update_header()

    def _on_pick_dataset_dir(self):
        if self._rec_state != RecState.IDLE:
            return
        ensure_data_root()
        start_dir = self._state.dataset_dir
        if start_dir is None or not start_dir.exists():
            raw_root = DATA_ROOT / "raw"
            start_dir = raw_root if raw_root.exists() else DATA_ROOT
        d = QFileDialog.getExistingDirectory(
            self, "选择 dataset 输出目录（可新建批次目录）", str(start_dir)
        )
        if not d:
            return
        self._last_saved_ep_idx = None
        self.btn_undo_last.setVisible(False)
        self._state.set_dataset(Path(d))
        self._state.save()
        self._sync_session_bar()
        self._show_toast(f"已切换目录: {Path(d).name}", ms=1800, kind="ok")

    def _on_new_batch(self):
        if self._rec_state != RecState.IDLE:
            return
        from PyQt6.QtWidgets import QInputDialog
        ensure_data_root()
        name, ok = QInputDialog.getText(
            self, "新建采集批次",
            "输入 raw/ 下的批次路径（例如 socket/v2 或 cube/v1）:",
            text="socket/v2",
        )
        if not ok or not name.strip():
            return
        rel = Path(name.strip().lstrip("/\\"))
        target = (DATA_ROOT / "raw" / rel)
        target.mkdir(parents=True, exist_ok=True)
        self._last_saved_ep_idx = None
        self.btn_undo_last.setVisible(False)
        self._state.set_dataset(target)
        self._state.save()
        self._sync_session_bar()
        self._show_toast(f"已新建批次: raw/{rel.as_posix()}", ms=2200, kind="ok")

    def set_preview_cameras(self, cams: dict | None):
        """由 MainWindow 注入只读预览相机（不动臂模式）。"""
        self._preview_cams = dict(cams) if cams else {}
        if not self._preview_cams and not self.hw.is_connected():
            self.cam_wrist.clear_preview("点左下角「预览相机」先看画面\n或点「连接硬件」开始遥操采集")
            self.cam_high.clear_preview("点左下角「预览相机」先看画面\n或点「连接硬件」开始遥操采集")

    def _on_undo_last_saved(self):
        if self._rec_state != RecState.IDLE or self._last_saved_ep_idx is None:
            return
        ds = self.recorder.dataset_dir
        if ds is None:
            return
        ep_idx = self._last_saved_ep_idx
        from PyQt6.QtWidgets import QMessageBox
        ans = QMessageBox.question(
            self, "撤销刚保存的 episode",
            f"确定删除刚才保存的 ep#{ep_idx}？\n（删除后不可恢复）",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            from nero_data_ui.controllers.dataset_service import DatasetService
            DatasetService().delete_episode(Path(ds), ep_idx)
            # 重置 recorder 缓存以便下次继续编号干净对齐
            self.recorder.set_dataset(self.recorder.dataset_dir, self.recorder.task)
            self._last_saved_ep_idx = None
            self.btn_undo_last.setVisible(False)
            self._update_header()
            self._show_toast(f"已撤销删除 ep#{ep_idx}", ms=2000, kind="warn")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "删除失败", repr(e))

    def _on_task_return(self):
        self._on_task_edited()
        self.le_task.clearFocus()

    def _on_task_edited(self):
        if self._rec_state != RecState.IDLE:
            return
        new_task = self.le_task.text().strip()
        if new_task != (self._state.task or ""):
            self._state.set_task(new_task)
            self._state.save()
            self._update_header()

    # ── 录制控制 ──────────────────────────────────
    def _ensure_session_chosen(self) -> bool:
        """第一次按录制前确保用户选了 dataset_dir + task。"""
        from PyQt6.QtWidgets import QInputDialog
        state = self._state
        # 如果用户刚在输入框填了任务但没按回车，先落盘
        if self.le_task.text().strip() and self.le_task.text().strip() != (state.task or ""):
            state.set_task(self.le_task.text().strip())
            state.save()

        if state.dataset_dir is not None and (state.task or "").strip():
            return True

        if state.dataset_dir is None:
            ensure_data_root()
            raw_root = DATA_ROOT / "raw"
            start_dir = raw_root if raw_root.exists() else DATA_ROOT
            d = QFileDialog.getExistingDirectory(
                self, "选择 dataset 输出目录（可新建批次目录）", str(start_dir),
            )
            if not d:
                return False
            state.set_dataset(Path(d))

        if not (state.task or "").strip():
            task, ok = QInputDialog.getText(
                self, "任务描述", "请输入任务名（训练用语言标签）:",
                text="plug the white charger into the socket",
            )
            if not ok or not task.strip():
                return False
            state.set_task(task.strip())

        state.save()
        self.recorder.set_dataset(state.dataset_dir, state.task)
        self._sync_session_bar()
        return True

    def toggle_recording(self):
        """SPACE 快捷键和主按钮: IDLE -> 开始录制; RECORDING -> 停止并保存; PAUSED -> 继续."""
        if self.recorder.is_saving():
            return
        if self._rec_state == RecState.RECORDING:
            self.save_episode()
            return
        if self._rec_state == RecState.IDLE and not self._ensure_session_chosen():
            return
        self.recorder.start_or_resume()

    def save_episode(self):
        state = self._state
        threshold_s = 3.0 if state.auto_discard_short else 0.0
        if threshold_s > 0 and self._rec_state in (RecState.RECORDING, RecState.PAUSED):
            frames = self.recorder.frame_count()
            fps = max(1, int(self.recorder.fps))
            if frames > 0 and frames < fps * threshold_s:
                self.recorder.discard()
                self._show_toast(
                    f"本条太短 ({frames}/{int(fps*threshold_s)} 帧)，已自动丢弃",
                    ms=2000, kind="warn",
                )
                return
        if self._ep_max_diff > 5.0 and getattr(self.hw, "collect_mode", None) != "software_teleop":
            from PyQt6.QtWidgets import QMessageBox
            ans = QMessageBox.question(
                self, "主从偏差较大",
                f"本条 episode 最大主从偏差 {self._ep_max_diff:.1f}°,"
                f"可能有打滑 / 卡住。\n确认保存?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.recorder.save()

    def discard_episode(self):
        if self._rec_state in (RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED):
            self.recorder.discard()
            self._show_toast("已丢弃当前条", ms=1500, kind="warn")

    # ── toast / alerts ────────────────────────────
    def _show_toast(self, msg: str, ms: int = 1500, kind: str = "err"):
        if kind == "ok":
            bg, fg = COLORS["toast_ok_bg"], COLORS["toast_ok_fg"]
        elif kind == "warn":
            bg, fg = COLORS["toast_warn_bg"], COLORS["toast_warn_fg"]
        else:
            bg, fg = COLORS["toast_bg"], COLORS["toast_fg"]
        self.toast_label.setStyleSheet(
            f"color: {fg}; background: {bg}; padding: 3px 10px; "
            f"border-radius: 10px; font-weight: 600; font-size: 12px;"
        )
        self.toast_label.setText(msg)
        self.toast_label.setVisible(True)
        self._toast_timer.start(ms)

    def _on_episode_saved(self, _path: str, ep_idx: int):
        self._last_saved_ep_idx = int(ep_idx)
        self.btn_undo_last.setText(f"↩ 删除刚存 ep#{ep_idx}")
        self.btn_undo_last.setVisible(True)
        self.btn_undo_last.setEnabled(True)
        self._show_toast(f"✓ 已保存 ep#{ep_idx}", ms=2000, kind="ok")

    def _on_low_fps(self, actual: float):
        if not self._state.recording_warn_low_fps:
            print(f"[low_fps] actual={actual:.1f}Hz target={self.recorder.fps}Hz (warn disabled)")
            return
        self._show_toast(f"⚠ 低帧率 {actual:.1f}/{self.recorder.fps} Hz", ms=1800, kind="warn")
        if not self._low_fps_warned:
            self._low_fps_warned = True
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "低帧率告警",
                f"录制 fps 低于目标 15% 以上（实测 {actual:.1f} Hz / 目标 {self.recorder.fps} Hz）。\n"
                "可能原因: USB 带宽不足 / CPU 满载 / 相机驱动卡顿。\n\n"
                "本条 episode 后续只会在顶部提示，不再弹窗。",
            )

    def _on_rec_state(self, st: RecState):
        self._rec_state = st
        rec_on = (st == RecState.RECORDING)
        self.cam_wrist.set_recording(rec_on)
        self.cam_high.set_recording(rec_on)
        if rec_on:
            self._stale_ticks_w = 0
            self._stale_ticks_h = 0
            self._stall_emitted_w = False
            self._stall_emitted_h = False
            self._last_saved_ep_idx = None
            self.btn_undo_last.setVisible(False)
        if st == RecState.IDLE:
            self._low_fps_warned = False
            self._ep_max_diff = 0.0
        self._update_button_states()
        self._update_header()

    def _update_button_states(self):
        st = self._rec_state
        idle = (st == RecState.IDLE)
        saving = (st == RecState.SAVING)
        has_active = st in (RecState.RECORDING, RecState.PAUSED, RecState.SAVE_FAILED)

        # 会话栏仅在 IDLE 可编辑
        self.btn_pick_dir.setEnabled(idle)
        self.btn_new_batch.setEnabled(idle)
        self.le_task.setEnabled(idle)
        self.btn_undo_last.setEnabled(idle and self._last_saved_ep_idx is not None)

        # 主按钮
        self.btn_start.setEnabled(not saving)
        if saving:
            self.btn_start.setText(tr("rec.saving", "正在保存..."))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_saving_bg"], COLORS["btn_saving_fg"]
            ))
        elif st == RecState.RECORDING:
            self.btn_start.setText(tr("rec.stop_save", "■ 停止并保存  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_rec_bg"], COLORS["btn_rec_fg"]
            ))
        elif st == RecState.PAUSED:
            self.btn_start.setText(tr("rec.resume", "▶ 继续录制  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_paused_bg"], COLORS["btn_paused_fg"]
            ))
        elif st == RecState.SAVE_FAILED:
            self.btn_start.setText(tr("rec.start", "● 开始录制  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_failed_bg"], COLORS["btn_failed_fg"]
            ))
        else:
            self.btn_start.setText(tr("rec.start", "● 开始录制  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_idle_bg"], COLORS["btn_idle_fg"]
            ))

        # 仅在 PAUSED / SAVE_FAILED 显示显式保存/重试保存按钮（正常流由 SPACE 一键停止并保存）
        show_save_btn = st in (RecState.PAUSED, RecState.SAVE_FAILED)
        self.btn_save.setVisible(show_save_btn)
        self.btn_save.setEnabled(show_save_btn and not saving)
        if st == RecState.SAVE_FAILED:
            self.btn_save.setText(tr("rec.save_retry", "重试保存  [S]"))
            self.btn_save.setStyleSheet(_btn_qss(
                COLORS["btn_save_bg"], COLORS["btn_save_fg"], border=COLORS["warn"]
            ))
        else:
            self.btn_save.setText(tr("rec.save", "保存  [S]"))
            self.btn_save.setStyleSheet(_btn_qss(
                COLORS["btn_save_bg"], COLORS["btn_save_fg"]
            ))

        # 丢弃按钮仅在有活跃录制/未保存数据时亮起
        self.btn_discard.setEnabled(has_active and not saving)
        self.btn_discard.setStyleSheet(_btn_qss(
            COLORS["btn_discard_bg"], COLORS["btn_discard_fg"],
            border=COLORS["btn_discard_border"],
        ))

    def _update_header(self, *_):
        badge_text, fg, bg = _state_badge_text(self._rec_state)
        if bg is not None:
            badge_html = (
                f"<span style='color:{fg};background:{bg};"
                f"padding:2px 8px;border-radius:4px;font-weight:700;'>{badge_text}</span>"
            )
        else:
            badge_html = (
                f"<span style='color:{fg};background:{COLORS['elevated']};"
                f"padding:2px 8px;border-radius:4px;font-weight:600;'>{badge_text}</span>"
            )

        _r = self.recorder._recorder
        ep_idx = _r.next_idx if _r is not None else self.recorder.saved_episode_count()
        frames = self.recorder.frame_count()
        fps = max(1, int(self.recorder.fps))
        cur_s = self.recorder._buffer.duration_s() if frames > 0 else 0.0
        target_eps = max(1, int(getattr(self._state, "target_episodes", 30)))
        target_secs = max(1, int(getattr(self._state, "target_episode_seconds", 15)))
        saved_n = self.recorder.saved_episode_count()
        pct = int(100 * saved_n / target_eps) if target_eps else 0

        last_save_ts = self.recorder.last_save_ts()
        if last_save_ts > 0.0:
            ago_s = int(time.monotonic() - last_save_ts)
            last_str = f" · 上次保存 {ago_s}s 前"
        else:
            last_str = ""

        fps_part = f" · {self._actual_fps:.1f} Hz" if self._rec_state == RecState.RECORDING else ""
        self.header_label.setText(
            f"{badge_html}  "
            f"<b>ep#{ep_idx}</b>  "
            f"<span style='color:{COLORS['muted']};'>本条 {cur_s:.1f}s / {target_secs}s ({frames} 帧){fps_part}{last_str}</span>"
        )
        self.progress_label.setText(
            f"<span style='color:{COLORS['muted']};'>进度</span> "
            f"<b>{saved_n} / {target_eps}</b> "
            f"<span style='color:{COLORS['muted']};'>({pct}%)</span>"
        )

        if self._rec_state == RecState.RECORDING:
            target_frames = target_secs * fps
            self.progress_bar.setRange(0, max(1, target_frames))
            self.progress_bar.setValue(min(frames, target_frames))
            chunk_color = COLORS["rec"] if frames >= target_frames else COLORS["ok"]
            self.progress_bar.setStyleSheet(
                f"QProgressBar {{ background: {COLORS['elevated']}; border: none; border-radius: 2px; }}"
                f"QProgressBar::chunk {{ background: {chunk_color}; border-radius: 2px; }}"
            )
            self.progress_bar.setVisible(True)
        else:
            self.progress_bar.setValue(0)
            self.progress_bar.setVisible(False)

    def _update_header_fps(self, fps: float):
        self._actual_fps = fps
        self._update_header()

    def _on_recorder_failed(self, err: str):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(self, "录制操作失败", err)

    def _on_recorder_info(self, title: str, text: str):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(self, title, text)

    def _on_cannot_start_failed(self):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(
            self, "上一条尚未处理",
            "上一条 episode 保存失败，数据仍在缓存中。\n请先点「重试保存」或「丢弃」后再开始新录制。",
        )

    # ── 硬件异常自动暂停 ──────────────────────────
    def _on_cam_stalled(self, name: str):
        self.recorder.auto_pause(f"{name} 摄像头卡帧")

    def _on_hw_can_disconnected(self):
        self.recorder.auto_pause("CAN 断开")

    def _on_auto_paused(self, reason: str):
        from PyQt6.QtWidgets import QMessageBox
        frames = self.recorder.frame_count()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("硬件中断，录制已暂停")
        box.setText(
            f"原因: {reason}\n"
            f"当前已采 {frames} 帧。\n\n"
            "请选择如何处理当前 episode:"
        )
        btn_save = box.addButton("保存当前 episode", QMessageBox.ButtonRole.AcceptRole)
        btn_discard = box.addButton("丢弃当前 episode", QMessageBox.ButtonRole.DestructiveRole)
        btn_wait = box.addButton("等硬件恢复后继续", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_discard)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_save:
            self.save_episode()
        elif clicked is btn_discard:
            self.recorder.discard()
        else:
            self._show_toast(f"已暂停 ({reason})，恢复后按 SPACE 继续或 BKSP 丢弃", ms=2500, kind="warn")

    # ── 10Hz preview tick ─────────────────────────
    def _tick(self):
        if not self.hw.is_connected():
            # 只读相机预览模式（不动臂）
            if self._preview_cams:
                for key, view in (("wrist", self.cam_wrist), ("high", self.cam_high)):
                    cam = self._preview_cams.get(key)
                    if cam is None:
                        continue
                    try:
                        st = cam.read()
                        if st is not None and st.value is not None and st.value.rgb is not None:
                            import numpy as _np
                            bgr = _np.ascontiguousarray(st.value.rgb[..., ::-1])
                            view.update_frame(bgr)
                    except Exception:
                        pass
            return

        ws = self.hw.get_cam_wrist_snapshot()
        hs = self.hw.get_cam_high_snapshot()
        if ws is not None and ws.rgb is not None:
            self.cam_wrist.update_frame(ws.rgb)
        if hs is not None and hs.rgb is not None:
            self.cam_high.update_frame(hs.rgb)

        w_idx = ws.frame_idx if (ws is not None and ws.rgb is not None) else self._last_wrist_idx
        h_idx = hs.frame_idx if (hs is not None and hs.rgb is not None) else self._last_high_idx
        if w_idx != self._last_wrist_idx:
            self._last_wrist_idx = w_idx
            self._stale_ticks_w = 0
            self._stall_emitted_w = False
        else:
            self._stale_ticks_w += 1
        if h_idx != self._last_high_idx:
            self._last_high_idx = h_idx
            self._stale_ticks_h = 0
            self._stall_emitted_h = False
        else:
            self._stale_ticks_h += 1

        if self._rec_state == RecState.RECORDING:
            if self._stale_ticks_w >= self.STALE_THRESHOLD_TICKS and not self._stall_emitted_w:
                self._stall_emitted_w = True
                self.recorder.cam_stalled.emit("wrist")
            if self._stale_ticks_h >= self.STALE_THRESHOLD_TICKS and not self._stall_emitted_h:
                self._stall_emitted_h = True
                self.recorder.cam_stalled.emit("high")

        leader = self.hw.get_leader_snapshot()
        follower = self.hw.get_follower_snapshot()
        if leader is None or follower is None:
            return

        lj = " ".join(f"{v:+6.1f}" for v in leader.joints_deg)
        fj = " ".join(f"{v:+6.1f}" for v in follower.joints_deg)
        diffs = [abs(l - f) for l, f in zip(leader.joints_deg, follower.joints_deg)]
        dj = " ".join(f"{d:5.1f}" for d in diffs)
        self.leader_label.setText(f"Leader  J: {lj}   grip: {leader.gripper_mm:.1f}mm")
        self.follow_label.setText(f"Follow J: {fj}")
        self.diff_label.setText(f"Diff:    {dj} deg")
        mono = "font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace; font-size: 11px;"
        max_diff = max(diffs) if diffs else 0.0
        warn_deg = 20.0 if getattr(self.hw, "collect_mode", None) == "software_teleop" else 5.0
        diff_color = COLORS["mono_red"] if max_diff > warn_deg else COLORS["mono_yellow"]
        self.diff_label.setStyleSheet(mono + f"color: {diff_color};")
        if self._rec_state == RecState.RECORDING and max_diff > self._ep_max_diff:
            self._ep_max_diff = float(max_diff)
