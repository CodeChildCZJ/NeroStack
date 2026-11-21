# nero_data_ui/modules/capture/live_view.py
"""Live View tab:双 cam + qpos 折叠 + 录制控制."""
import time
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QProgressBar,
)
from nero_data_ui.app.theme import COLORS
from nero_data_ui.app.i18n import tr
from nero_data_ui.app.paths import DATA_ROOT, ensure_data_root
from nero_data_ui.controllers.hardware_manager import HardwareManager
from nero_data_ui.controllers.recorder_controller import RecorderController, RecState
from nero_data_ui.widgets.camera_view import CameraView
from nero_data_ui.widgets.collapsible import CollapsibleSection


# B4: 状态徽章用 padding+背景的块状高亮代替单色文本,RECORDING 一眼可见。
# 文本走 i18n,英文 fallback 已写在 default 里。
def _state_badge_text(st: RecState) -> tuple[str, str, str | None]:
    if st == RecState.IDLE:
        return (tr("rec.badge.idle", "[IDLE]"), COLORS["muted"], None)
    if st == RecState.RECORDING:
        return (tr("rec.badge.recording", "● REC"),
                COLORS["btn_rec_fg"], COLORS["btn_rec_bg"])
    if st == RecState.PAUSED:
        return (tr("rec.badge.paused", "⏸ PAUSED"),
                COLORS["btn_paused_fg"], COLORS["btn_paused_bg"])
    if st == RecState.SAVING:
        return (tr("rec.badge.saving", "💾 SAVING"),
                COLORS["btn_saving_fg"], COLORS["saving"])
    if st == RecState.SAVE_FAILED:
        return (tr("rec.badge.failed", "⚠ FAILED"),
                COLORS["btn_failed_fg"], COLORS["save_failed_bg"])
    return ("?", COLORS["muted"], None)


# B4: 录制 3 按钮的 QSS 样式表生成器
def _btn_qss(bg: str, fg: str, border: str | None = None) -> str:
    border_decl = f"border: 1px solid {border};" if border else "border: 1px solid #555;"
    return (
        f"QPushButton {{ background: {bg}; color: {fg}; {border_decl} "
        f"padding: 6px 12px; border-radius: 3px; font-weight: bold; }}"
        f"QPushButton:hover {{ background: {bg}; color: {fg}; }}"
        f"QPushButton:disabled {{ background: #2a2a2a; color: #666; border: 1px solid #444; }}"
    )


class LiveViewTab(QWidget):
    def __init__(self, hw: HardwareManager, recorder: RecorderController):
        super().__init__()
        self.hw = hw
        self.recorder = recorder

        # 顶部 header(RichText)
        # B5: 拆成 2 行
        #   header_label    上行:Task + 状态徽章 + ep# + frames + actual + last save
        #   progress_label  下行:Saved N/M • This ep Xs/Ys
        # 下方再加 QProgressBar(RECORDING 时显示本条进度,IDLE 时归零)。
        self.header_label = QLabel("Task: -    [IDLE]    no episode")
        self.header_label.setTextFormat(Qt.TextFormat.RichText)
        self.header_label.setStyleSheet("font-size: 13px; padding: 4px 4px 0 4px;")
        self.header_label.setWordWrap(True)

        self.progress_label = QLabel("")
        self.progress_label.setTextFormat(Qt.TextFormat.RichText)
        self.progress_label.setStyleSheet(
            f"font-size: 11px; color: {COLORS['muted']}; padding: 0 4px 4px 4px;"
        )
        self.progress_label.setWordWrap(True)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(4)
        self.progress_bar.setStyleSheet(
            "QProgressBar { background: #2a2a2a; border: none; border-radius: 2px; }"
            f"QProgressBar::chunk {{ background: {COLORS['ok']}; border-radius: 2px; }}"
        )
        self.progress_bar.setVisible(False)

        # S1: 右上角 toast(low fps / discard 提示);1s 后自动清。
        self.toast_label = QLabel("")
        self.toast_label.setStyleSheet(
            f"color: {COLORS['toast_fg']}; background: {COLORS['toast_bg']};"
            " padding: 4px 8px; border-radius: 3px; font-weight: bold;"
        )
        self.toast_label.setVisible(False)
        self.toast_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(lambda: self.toast_label.setVisible(False))
        header_row = QHBoxLayout()
        header_row.addWidget(self.header_label, 1)
        header_row.addWidget(self.toast_label)

        # 双 cam
        self.cam_wrist = CameraView("WRIST")
        self.cam_high = CameraView("HIGH")
        cam_row = QHBoxLayout()
        cam_row.addWidget(self.cam_wrist, 1)
        cam_row.addWidget(self.cam_high, 1)

        # 录制按钮行
        self.btn_start = QPushButton(tr("rec.start", "● START  [SPACE]"))
        self.btn_save = QPushButton(tr("rec.save", "💾 SAVE  [S]"))
        self.btn_discard = QPushButton(tr("rec.discard", "🗑 DISCARD  [BKSP]"))
        for b in (self.btn_start, self.btn_save, self.btn_discard):
            b.setMinimumHeight(36)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_start, 1)
        btn_row.addWidget(self.btn_save, 1)
        btn_row.addWidget(self.btn_discard, 1)
        self.btn_start.clicked.connect(self.toggle_recording)
        self.btn_save.clicked.connect(self.save_episode)
        self.btn_discard.clicked.connect(self.discard_episode)

        # 折叠详情 — qpos/action 数值 (默认展开/折叠由 Settings.show_details_default 决定)
        from nero_data_ui.app.state import get_app_state
        _details_expanded = bool(get_app_state().show_details_default)
        self.details = CollapsibleSection("Details (qpos / follower / diff)", expanded=_details_expanded)
        details_layout = QHBoxLayout()
        details_layout.setContentsMargins(8, 4, 8, 4)
        self.leader_label = QLabel("Leader: -")
        self.follow_label = QLabel("Follow: -")
        self.diff_label = QLabel("Diff: -")
        mono = "font-family: Consolas, 'Courier New', monospace; font-size: 11px;"
        self.leader_label.setStyleSheet(mono + f"color: {COLORS['mono_cyan']};")    # 青
        self.follow_label.setStyleSheet(mono + f"color: {COLORS['mono_green']};")   # 绿
        self.diff_label.setStyleSheet(mono + f"color: {COLORS['mono_yellow']};")    # 黄
        details_layout.addWidget(self.leader_label, 1)
        details_layout.addWidget(self.follow_label, 1)
        details_layout.addWidget(self.diff_label, 1)
        self.details.set_content_layout(details_layout)

        # 主 layout
        layout = QVBoxLayout(self)
        layout.addLayout(header_row)
        # B5: header 下面紧跟 progress_label + 4px ProgressBar
        layout.addWidget(self.progress_label)
        layout.addWidget(self.progress_bar)
        layout.addLayout(cam_row, 1)
        layout.addLayout(btn_row)
        layout.addWidget(self.details)

        # Phase C (2026-06-05): UI tick 降到 10Hz(100ms),只做预览刷新。
        # 录制循环已搬到 RecorderController._RecordThread,UI 主线程不再 add_frame。
        # 预览 10Hz 足够 — 人眼分不出 10/60Hz 摄像头预览差别,但 100ms 内核 schedule
        # 余量大得多,Tab 切换 / Browser 弹窗都不会拖累 _RecordThread 的 30Hz。
        # STALE_THRESHOLD_TICKS 改成 10(10Hz × 1s) — 物理阈值仍 ~1s。
        self.UI_TICK_HZ = 10
        self.timer = QTimer()
        self.timer.setInterval(int(1000 / self.UI_TICK_HZ))
        self.timer.timeout.connect(self._tick)

        # A1: cam stale 检测(保留在 LiveView,纯检测层,与 record thread 解耦)
        # 10Hz tick × 10 = ~1s,与 60Hz × 60 同物理阈值。cam 物理上限 30fps,
        # 10Hz tick 下每 3 帧能见 1 新 idx,误报概率仍极低。
        self.STALE_THRESHOLD_TICKS = 10
        self._last_wrist_idx = -1
        self._last_high_idx = -1
        self._stale_ticks_w = 0
        self._stale_ticks_h = 0
        # 每次 stall 只 emit 一次,frame_idx 重新前进才允许再次 emit,
        # 避免持续刷屏。signal 接 _on_cam_stalled → recorder.auto_pause。
        self._stall_emitted_w = False
        self._stall_emitted_h = False

        # 状态 + 订阅 recorder
        self._actual_fps = 0.0
        self._rec_state = RecState.IDLE
        self.recorder.state_changed.connect(self._on_rec_state)
        # P1-2: 不再把 frame_count_changed (30Hz) 接到 _update_header — RichText
        # 全量重建 + saved_episode_count + setText × 2 + ProgressBar update 在主线程
        # 30Hz 砸,会拖累 cam 预览。header 上的 frames 字段由下方 _header_refresh_timer
        # 1Hz 重画足够(用户看不出 1Hz vs 30Hz 的差);progress_bar 一同 1Hz 刷新。
        self.recorder.actual_fps_changed.connect(self._update_header_fps)
        # 任何失败(start 初始化 / save)都弹 dialog,避免沉默
        self.recorder.save_failed.connect(self._on_recorder_failed)
        # Plan3 T8: realstack 后端的非失败提示 (如"已保存但侧车写失败"); 旧 RecorderController 没有该信号
        if hasattr(self.recorder, "info_message"):
            self.recorder.info_message.connect(self._on_recorder_info)
        # B1: SAVE_FAILED 状态下按 SPACE,recorder 不再静默销毁 buffer,改发此信号
        self.recorder.cannot_start_in_failed_state.connect(self._on_cannot_start_failed)
        # S1: recorder 已 emit low_fps_warning 但没人接,header 右侧加 toast,
        #     首次低帧弹一次 dialog(_low_fps_warned 防刷屏)。
        self.recorder.low_fps_warning.connect(self._on_low_fps)
        # C5: cam stall(A1) / CAN 死(C2)→ 调 recorder.auto_pause(reason)。
        # 多源同时打:第一次 auto_pause 把状态从 RECORDING 切到 PAUSED,后续调用
        # 在 RecorderController 内部按状态早退,LiveView 这层不需要再去重。
        # recorder.auto_paused → 弹模态 QMessageBox 三选项(保存 / 丢弃 / 等恢复)。
        self.recorder.cam_stalled.connect(self._on_cam_stalled)
        self.hw.can_disconnected.connect(self._on_hw_can_disconnected)
        self.recorder.auto_paused.connect(self._on_auto_paused)
        # 订阅 AppState 让 Settings 改 task/dataset 后 header 立刻刷新
        from nero_data_ui.app.state import get_app_state
        _st = get_app_state()
        _st.task_changed.connect(lambda _t: self._update_header())
        _st.dataset_changed.connect(lambda _p: self._update_header())

        self._update_button_states()
        self._update_header()

        # S1: 首次低帧弹一次 dialog,之后只 toast,防刷屏。
        # 每条 episode 重新允许一次弹窗(_on_rec_state 重置)。
        self._low_fps_warned: bool = False
        # S3: 录制中累计主从最大偏差,save 前判 > 5° 弹确认。每 ep 重置。
        self._ep_max_diff: float = 0.0

        # B5: 1Hz 刷新 header — 仅为 "last save: Ns ago" 这个时刻数据,
        # 其它字段由原有 60Hz tick / signal 即时更新。单独 timer 简单可靠,
        # 不必塞 piggyback;1Hz 开销可忽略。
        self._header_refresh_timer = QTimer(self)
        self._header_refresh_timer.setInterval(1000)
        self._header_refresh_timer.timeout.connect(self._update_header)
        self._header_refresh_timer.start()

    # ── lifecycle ─────────────────────────────────
    def start(self):
        self.timer.start()

    def stop(self):
        self.timer.stop()

    # Phase C: fps 变更不再影响 UI tick(录制由 _RecordThread 跟 fps,
    # 它在 RECORDING 进入时被新建,会读 self.recorder.fps 当前值)。
    # 这里保留一个空 slot 是为了不破坏外部 signal 连接(若有);如果以后
    # 想让 _RecordThread fps 中途生效,需要在 RecorderController 里
    # restart record_thread。

    # ── 录制控制 ──────────────────────────────────
    def _ensure_session_chosen(self) -> bool:
        """第一次按录制前确保用户选了 dataset_dir + task,否则弹对话框.

        P1-4: 之前只判 dataset_dir,task 为空("") 也直接返回 True →
        recorder.task = "untitled",训练侧 prompt 全是 "untitled",ACT/π0 学
        不到语言条件。这里要求 dataset_dir 和 task 都非空才放行,否则
        分别弹目录选择 / task 输入对话框补齐。
        """
        from nero_data_ui.app.state import get_app_state
        from PyQt6.QtWidgets import QFileDialog, QInputDialog
        state = get_app_state()
        # 两个都已经有 → 直接放行
        if state.dataset_dir is not None and (state.task or "").strip():
            return True

        # 缺 dataset_dir 才弹目录选择
        if state.dataset_dir is None:
            ensure_data_root()
            d = QFileDialog.getExistingDirectory(
                self, "选择 dataset 输出目录(可选新目录)",
                str(DATA_ROOT),
            )
            if not d:
                return False
            from pathlib import Path
            state.set_dataset(Path(d))

        # 缺 task 才弹输入框(已有 task 则用现成值,不打扰用户)
        if not (state.task or "").strip():
            task, ok = QInputDialog.getText(
                self, "任务名", "task 字符串(模型训练时的语言标签):",
                text="pick the cube and place it in the box",
            )
            if not ok or not task.strip():
                return False
            state.set_task(task.strip())

        state.save()
        # 同步到 recorder(set_dataset 接受 task 参数,内部 IDLE 才生效 — 这里
        # 入口就是 IDLE → 第一次录制,可以直接切)
        self.recorder.set_dataset(state.dataset_dir, state.task)
        self._update_header()
        return True

    def toggle_recording(self):
        if self.recorder.is_saving():
            return
        if self._rec_state == RecState.RECORDING:
            self.recorder.pause()
            return
        # IDLE/PAUSED/SAVE_FAILED → 开始/继续
        if self._rec_state == RecState.IDLE and not self._ensure_session_chosen():
            return
        self.recorder.start_or_resume()

    def save_episode(self):
        # S2: auto_discard_short — episode 太短直接丢弃,不写盘。
        # auto_discard_short 为 bool 时:开 → 阈值 3.0s。后续若改 float 可直接覆盖。
        from nero_data_ui.app.state import get_app_state
        state = get_app_state()
        threshold_s = 0.0
        if state.auto_discard_short:
            threshold_s = 3.0
        if threshold_s > 0 and self._rec_state in (RecState.RECORDING, RecState.PAUSED):
            frames = self.recorder.frame_count()
            fps = max(1, int(self.recorder.fps))
            if frames > 0 and frames < fps * threshold_s:
                self.recorder.discard()
                self._show_toast(
                    f"Episode 太短 ({frames}/{int(fps*threshold_s)}帧), 已丢弃", ms=1500,
                )
                return
        # S3: 主从偏差超阈值 → save 前弹确认,防误录打滑数据
        # (realstack software_teleop 不弹: 从臂经安全链 + 运控后端跟随, 快拖时正常跟踪滞后就 > 5°, 不是打滑)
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
        self.recorder.discard()

    # ── S1: low fps + toast ───────────────────────
    def _show_toast(self, msg: str, ms: int = 1000):
        """右上角红色 toast,ms 后自动清。"""
        self.toast_label.setText(msg)
        self.toast_label.setVisible(True)
        self._toast_timer.start(ms)

    def _on_low_fps(self, actual: float):
        """RecorderController.low_fps_warning → toast,首次再弹 dialog。
        Settings.recording_warn_low_fps=False 时只 console log,不打扰 UI。"""
        from nero_data_ui.app.state import get_app_state
        state = get_app_state()
        if not state.recording_warn_low_fps:
            print(f"[low_fps] actual={actual:.1f}Hz target={self.recorder.fps}Hz (warn disabled)")
            return
        self._show_toast(f"⚠ 低帧率 {actual:.1f}/{self.recorder.fps}Hz", ms=1500)
        if not self._low_fps_warned:
            self._low_fps_warned = True
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "低帧率告警",
                f"录制 fps 低于目标 15% 以上(实测 {actual:.1f}Hz / 目标 {self.recorder.fps}Hz)。\n"
                "可能原因:USB 带宽不足 / CPU 满载 / cam 驱动卡。\n\n"
                "本次 episode 后续只会在右上角 toast 提示,不再弹窗。",
            )

    def _on_rec_state(self, st: RecState):
        self._rec_state = st
        rec_on = (st == RecState.RECORDING)
        self.cam_wrist.set_recording(rec_on)
        self.cam_high.set_recording(rec_on)
        # Phase C: 进入 RECORDING 时清零 stall 检测窗口 — _RecordThread 自己
        # 起后会立刻拉 snapshot,这里只是确保 stall 邦定的 _last_*_idx 跟着新
        # episode 重置,避免上次 episode 末尾的 stale 计数被带过来。
        if rec_on:
            self._stale_ticks_w = 0
            self._stale_ticks_h = 0
            self._stall_emitted_w = False
            self._stall_emitted_h = False
        # S1+S3: 每次回到 IDLE(新 ep 起点)重置低帧告警 + 主从偏差累计
        if st == RecState.IDLE:
            self._low_fps_warned = False
            self._ep_max_diff = 0.0
        self._update_button_states()
        self._update_header()

    def _update_button_states(self):
        st = self._rec_state
        saving = (st == RecState.SAVING)
        # SAVING 时全部禁用
        self.btn_start.setEnabled(not saving)
        self.btn_save.setEnabled(not saving)
        self.btn_discard.setEnabled(not saving)
        # B4: 按状态切按钮配色 + 文字
        # btn_start
        if saving:
            self.btn_start.setText(tr("rec.saving", "💾 SAVING..."))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_saving_bg"], COLORS["btn_saving_fg"]
            ))
        elif st == RecState.RECORDING:
            self.btn_start.setText(tr("rec.pause", "⏸ PAUSE  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_rec_bg"], COLORS["btn_rec_fg"]
            ))
        elif st == RecState.PAUSED:
            self.btn_start.setText(tr("rec.resume", "▶ RESUME  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_paused_bg"], COLORS["btn_paused_fg"]
            ))
        elif st == RecState.SAVE_FAILED:
            self.btn_start.setText(tr("rec.start", "● START  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_failed_bg"], COLORS["btn_failed_fg"]
            ))
        else:   # IDLE
            self.btn_start.setText(tr("rec.start", "● START  [SPACE]"))
            self.btn_start.setStyleSheet(_btn_qss(
                COLORS["btn_idle_bg"], COLORS["btn_idle_fg"]
            ))

        # btn_save:常态蓝底;SAVE_FAILED 高亮提示用户重试
        if st == RecState.SAVE_FAILED:
            # 用 warn 黄色边框 + 加粗 SAVE,提示用户这是重试按钮
            self.btn_save.setText(tr("rec.save_retry", "⚠ SAVE (RETRY)  [S]"))
            self.btn_save.setStyleSheet(_btn_qss(
                COLORS["btn_save_bg"], COLORS["btn_save_fg"], border=COLORS["warn"]
            ))
        else:
            self.btn_save.setText(tr("rec.save", "💾 SAVE  [S]"))
            self.btn_save.setStyleSheet(_btn_qss(
                COLORS["btn_save_bg"], COLORS["btn_save_fg"]
            ))

        # btn_discard:暗红边框(危险动作);SAVING 时由 setEnabled(False) 自然变灰
        self.btn_discard.setStyleSheet(_btn_qss(
            "#3c3c3c", COLORS["mono_red"], border=COLORS["btn_discard_border"]
        ))

    def _update_header(self, *_):
        # B4: 状态徽章用 padding 背景块,RECORDING 一眼可见
        badge_text, fg, bg = _state_badge_text(self._rec_state)
        if bg is not None:
            badge_html = (
                f"<span style='color:{fg};background:{bg};"
                f"padding:1px 6px;border-radius:3px;font-weight:bold;'>{badge_text}</span>"
            )
        else:
            badge_html = f"<span style='color:{fg};font-weight:bold;'>{badge_text}</span>"

        task = self.recorder.task or "-"
        _r = self.recorder._recorder
        ep_idx = _r.next_idx if _r is not None else 0
        frames = self.recorder.frame_count()
        fps = max(1, int(self.recorder.fps))

        # B5: last save 时间(秒)
        last_save_ts = self.recorder.last_save_ts()
        if last_save_ts > 0.0:
            ago_s = int(time.monotonic() - last_save_ts)
            last_save_str = f"last save: {ago_s}s ago"
        else:
            last_save_str = "last save: -"

        # 上行:Task + badge + ep# + frames + actual + last save
        self.header_label.setText(
            f"Task: {task}    {badge_html}    "
            f"ep#{ep_idx}  frames={frames}  actual={self._actual_fps:.1f}Hz  "
            f"<span style='color:{COLORS['muted']};'>•  {last_save_str}</span>"
        )

        # B5: 下行 — Saved N/M + This ep Xs/Ys
        from nero_data_ui.app.state import get_app_state
        state = get_app_state()
        target_eps = max(1, int(getattr(state, "target_episodes", 30)))
        target_secs = max(1, int(getattr(state, "target_episode_seconds", 15)))
        saved_n = self.recorder.saved_episode_count()
        pct = int(100 * saved_n / target_eps) if target_eps else 0
        # 真实墙钟时间,不是 frames/fps (fps 是设置值,actual 可能远低)
        cur_s = self.recorder._buffer.duration_s() if frames > 0 else 0.0
        self.progress_label.setText(
            f"Saved <b>{saved_n}/{target_eps}</b> ({pct}%)  "
            f"<span style='color:{COLORS['muted']};'>•</span>  "
            f"This ep: <b>{cur_s:.1f}s</b>/{target_secs}s"
        )

        # B5: ProgressBar — RECORDING 时显示本条 frames / (target_secs * fps)
        if self._rec_state == RecState.RECORDING:
            target_frames = target_secs * fps
            self.progress_bar.setRange(0, max(1, target_frames))
            self.progress_bar.setValue(min(frames, target_frames))
            # 满了变红(超时提示)
            if frames >= target_frames:
                chunk_color = COLORS["rec"]
            else:
                chunk_color = COLORS["ok"]
            self.progress_bar.setStyleSheet(
                "QProgressBar { background: #2a2a2a; border: none; border-radius: 2px; }"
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
        """RecorderController.save_failed → 弹 dialog,start_or_resume 和 save 失败共用此路径."""
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(self, "录制操作失败", err)

    def _on_recorder_info(self, title: str, text: str):
        """Plan3 T8: realstack 后端 info_message → information 框 (不是"录制操作失败")。"""
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.information(self, title, text)

    def _on_cannot_start_failed(self):
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.warning(
            self, "上一条尚未处理",
            "上一条 episode 保存失败,buffer 仍保留。\n请先点 SAVE 重试,或 DISCARD 丢弃后再开始新录制。",
        )

    # ── C5: 硬件异常 → auto_pause → 三选项弹窗 ─────────
    def _on_cam_stalled(self, name: str):
        """A1 检测:某 cam 连续 60 tick 没新 frame_idx → 自动 pause。"""
        self.recorder.auto_pause(f"{name} 摄像头卡帧")

    def _on_hw_can_disconnected(self):
        """C2 检测:USB-CAN > 5s 没收到帧(边沿触发,只来一次)→ 自动 pause。"""
        self.recorder.auto_pause("CAN 断开")

    def _on_auto_paused(self, reason: str):
        """C5: RecorderController.auto_paused → 模态三选项 QMessageBox。

        状态保证(RecorderController.auto_pause 只在 RECORDING→PAUSED 时 emit):
          * 第一个 reason 触发后 state == PAUSED,后续 cam_stalled / can_disconnected
            再调 auto_pause 都 no-op,不会再触发本回调 → 单次弹窗。
          * 弹窗 modal,期间用户没法按 SPACE / SAVE / DISCARD,不会与状态机打架。

        三选项:
          * Save:走标准 save 路径(self.recorder.save())。当前已采的部分写盘。
          * Discard:走标准 discard 路径(self.recorder.discard())。当前 ep 扔掉。
          * Wait:不动状态,保持 PAUSED;用户硬件恢复后按 SPACE 走 start_or_resume →
                  从 PAUSED 直接 _set_state(RECORDING)(start_or_resume 里
                  IDLE 分支才会 _reset_episode,PAUSED 进来不会丢 buffer)。
        """
        from PyQt6.QtWidgets import QMessageBox
        frames = self.recorder.frame_count()
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("硬件中断,录制已暂停")
        box.setText(
            f"原因: {reason}\n"
            f"当前已采 {frames} 帧。\n\n"
            "请选择如何处理当前 episode:"
        )
        btn_save = box.addButton("保存当前 episode", QMessageBox.ButtonRole.AcceptRole)
        btn_discard = box.addButton("丢弃当前 episode", QMessageBox.ButtonRole.DestructiveRole)
        btn_wait = box.addButton("等硬件恢复后继续", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_wait)
        box.exec()
        clicked = box.clickedButton()
        if clicked is btn_save:
            # P1-4: 走 save_episode() 而非 recorder.save() — 前者跑完整守门
            # (auto_discard_short 阈值 + max_diff > 5° 确认弹窗)。硬件中断时
            # 打滑 / 超短 ep 概率更大反而更需要这两道守门。
            # save_episode 在 0 帧时也会被 recorder.save() 内部早退,无副作用。
            self.save_episode()
        elif clicked is btn_discard:
            self.recorder.discard()
        else:
            # btn_wait 或窗口被关:保持 PAUSED,用户硬件恢复后按 SPACE 自行 RESUME。
            self._show_toast(f"已暂停 ({reason}),等硬件恢复后按 SPACE 继续", ms=2000)

    # ── 10Hz preview tick ─────────────────────────
    # Phase C (2026-06-05):本 tick **不再做 add_frame**。录制路径完整搬到
    # RecorderController._RecordThread,主线程只负责:
    #   1. cam 预览 (CameraView.update_frame)
    #   2. leader/follower 数值显示 (details panel)
    #   3. cam stale 检测 (frame_idx 单调递增检查)→ recorder.cam_stalled
    #   4. 主从偏差累计 (_ep_max_diff,save 前弹确认)
    # 节奏 10Hz 足够 — 人眼分不出 10/60Hz 摄像头预览差,Tab 切换 / Browser 弹窗
    # 不会拖累 30Hz 录制线程。header / progress 由 frame_count_changed signal
    # 即时刷,B5 last_save 由 1Hz _header_refresh_timer 刷。
    def _tick(self):
        if not self.hw.is_connected():
            return

        ws = self.hw.get_cam_wrist_snapshot()
        hs = self.hw.get_cam_high_snapshot()
        # 显示路径:即使卡帧也照常 update_frame(用户能看到"画面冻结"
        # 比黑屏好,也方便确认问题确实在 USB 那头)
        if ws is not None and ws.rgb is not None:
            self.cam_wrist.update_frame(ws.rgb)
        if hs is not None and hs.rgb is not None:
            self.cam_high.update_frame(hs.rgb)

        # A1: cam stale 检测 — 只检测,不影响 record thread。
        # ws/hs 整体为 None(刚 connect)按 stale 计数处理。
        w_idx = ws.frame_idx if (ws is not None and ws.rgb is not None) else self._last_wrist_idx
        h_idx = hs.frame_idx if (hs is not None and hs.rgb is not None) else self._last_high_idx
        w_fresh = (w_idx != self._last_wrist_idx)
        h_fresh = (h_idx != self._last_high_idx)
        if w_fresh:
            self._last_wrist_idx = w_idx
            self._stale_ticks_w = 0
            self._stall_emitted_w = False
        else:
            self._stale_ticks_w += 1
        if h_fresh:
            self._last_high_idx = h_idx
            self._stale_ticks_h = 0
            self._stall_emitted_h = False
        else:
            self._stale_ticks_h += 1

        # 录制中 + 任一 cam stale 超阈值 → emit 一次 cam_stalled。
        # IDLE/PAUSED 不打扰。recorder.cam_stalled 路由到 _on_cam_stalled →
        # recorder.auto_pause(reason),三选项弹窗。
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

        # 详情显示
        lj = " ".join(f"{v:+6.1f}" for v in leader.joints_deg)
        fj = " ".join(f"{v:+6.1f}" for v in follower.joints_deg)
        diffs = [abs(l - f) for l, f in zip(leader.joints_deg, follower.joints_deg)]
        dj = " ".join(f"{d:5.1f}" for d in diffs)
        self.leader_label.setText(f"Leader  J: {lj}   grip: {leader.gripper_mm:.1f}mm")
        self.follow_label.setText(f"Follow J: {fj}")
        self.diff_label.setText(f"Diff:    {dj} deg")
        mono = "font-family: Consolas, 'Courier New', monospace; font-size: 11px;"
        max_diff = max(diffs) if diffs else 0
        diff_color = COLORS["mono_red"] if max_diff > 5.0 else COLORS["mono_yellow"]
        self.diff_label.setStyleSheet(mono + f"color: {diff_color};")
        # S3: 录制中累计 max diff,save 前弹确认。仅 RECORDING(PAUSED 不再累计)。
        if self._rec_state == RecState.RECORDING and max_diff > self._ep_max_diff:
            self._ep_max_diff = float(max_diff)
