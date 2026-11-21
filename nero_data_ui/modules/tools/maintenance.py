"""Maintenance tab — dataset 级别维护操作.

目前只有一个按钮:Finalize current dataset(算 meta/stats.json)。

为什么单独一个 tab 而不塞 Settings:
  * Settings 全是"改配置 + Apply",这里是"对当前 dataset 跑命令",语义不同
  * 后续可能加更多 dataset 级别操作(回填 episodes_stats / 重算 task index ...)
"""
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QPlainTextEdit,
    QProgressBar, QMessageBox, QFileDialog,
)

from nero_data_ui.controllers.recorder_controller import RecorderController, RecState
from nero_data_ui.widgets.collapsible import CollapsibleSection
from nero_data_ui.app.paths import DATA_ROOT, ensure_data_root


class MaintenanceTab(QWidget):
    def __init__(self, recorder: RecorderController):
        super().__init__()
        self.recorder = recorder
        self._running = False

        layout = QVBoxLayout(self)

        # === Finalize dataset (stats.json) ===
        sec = CollapsibleSection("Finalize Dataset (compute meta/stats.json)", expanded=True)
        body = QVBoxLayout()
        info = QLabel(
            "聚合 meta/episodes_stats.jsonl → 写 meta/stats.json。\n"
            "训练 ACT / π0 等 policy 时需要 stats.json 做归一化。\n"
            "现代 LeRobot v2.1 在 save_episode 时已自动写 episodes_stats.jsonl,\n"
            "这里只把内存里聚合的 dataset-level stats 显式落盘(实测 < 1 秒)。"
        )
        info.setStyleSheet("color: #888;")
        info.setWordWrap(True)

        top = QHBoxLayout()
        self.btn_finalize = QPushButton("🔧 Finalize current dataset")
        self.btn_refresh = QPushButton("🔄 Refresh ep count")
        self.btn_switch = QPushButton("📂 Switch to another dataset...")
        top.addWidget(self.btn_finalize)
        top.addWidget(self.btn_refresh)
        top.addWidget(self.btn_switch)
        top.addStretch(1)

        self.ep_count_label = QLabel("Episodes saved: ?")
        self.ep_count_label.setStyleSheet("font-weight: bold;")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)   # indeterminate
        self.progress.hide()
        self.status = QLabel("Idle.")
        self.status.setStyleSheet("color: #888;")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet(
            "font-family: Consolas, 'Courier New', monospace; font-size: 11px;"
        )
        self.log.setMinimumHeight(120)

        body.addWidget(info)
        body.addLayout(top)
        body.addWidget(self.ep_count_label)
        body.addWidget(self.progress)
        body.addWidget(self.status)
        body.addWidget(self.log)
        sec.set_content_layout(body)
        layout.addWidget(sec)
        layout.addStretch(1)

        # signals
        self.btn_finalize.clicked.connect(self._do_finalize)
        self.btn_refresh.clicked.connect(self._refresh_ep_count)
        self.btn_switch.clicked.connect(self._do_switch_dataset)
        self.recorder.finalize_started.connect(self._on_started)
        self.recorder.finalize_succeeded.connect(self._on_ok)
        self.recorder.finalize_failed.connect(self._on_fail)
        self.recorder.episode_saved.connect(lambda *_: self._refresh_ep_count())

    # ---- lifecycle ----
    def on_enter(self):
        self._refresh_ep_count()

    def on_leave(self):
        pass

    # ---- helpers ----
    def _refresh_ep_count(self):
        try:
            n = self.recorder.saved_episode_count()
        except Exception as e:
            self.ep_count_label.setText(f"Episodes saved: ? ({e!r})")
            self.btn_finalize.setEnabled(False)
            return
        ds_dir = self.recorder.dataset_dir
        ds_str = str(ds_dir) if ds_dir else "(unset)"
        self.ep_count_label.setText(f"Episodes saved: {n}    dataset: {ds_str}")
        # 只在 IDLE 且 n > 0 才允许 finalize
        ok = (n > 0
              and not self._running
              and self.recorder.state() == RecState.IDLE)
        self.btn_finalize.setEnabled(ok)

    def _do_finalize(self):
        if self._running:
            return
        if self.recorder.state() != RecState.IDLE:
            QMessageBox.warning(
                self, "录制未结束",
                "请先在 采集 tab 把当前 episode SAVE 或 DISCARD,再来 finalize。",
            )
            return
        self.log.clear()
        self.log.appendPlainText("[finalize] 启动后台聚合 + 写 stats.json ...")
        self.recorder.finalize_dataset()

    def _do_switch_dataset(self):
        """切到另一个已有 dataset(选 dataset 根目录,里面应有 meta/info.json)。"""
        if self.recorder.state() != RecState.IDLE:
            QMessageBox.warning(
                self, "录制未结束",
                "请先 SAVE / DISCARD 当前 episode,再切换 dataset。",
            )
            return
        ensure_data_root()
        d = QFileDialog.getExistingDirectory(
            self, "选择 dataset 根目录(里面应有 meta/info.json)",
            str(DATA_ROOT),
        )
        if not d:
            return
        p = Path(d)
        info = p / "meta" / "info.json"
        if not info.exists():
            QMessageBox.warning(
                self, "不是有效 dataset",
                f"{p} 下没有 meta/info.json,不是 LeRobot dataset。\n"
                "如果想新建,去 采集 tab 按 SPACE 选新目录。",
            )
            return
        from nero_data_ui.app.state import get_app_state
        state = get_app_state()
        state.set_dataset(p)
        state.save()
        # set_dataset 会经 main_window → recorder.set_dataset 把 _recorder 清掉,
        # 下次 SPACE 时 lazy 重建
        self._refresh_ep_count()
        self.log.appendPlainText(f"[switch] 切到 {p}")
        QMessageBox.information(
            self, "Dataset 已切换",
            f"已切到 {p}\nepisodes saved: {self.recorder.saved_episode_count()}",
        )

    def _on_started(self):
        self._running = True
        self.progress.show()
        self.status.setText("Running ...")
        self.status.setStyleSheet("color: #d7ba7d; font-weight: bold;")
        self.btn_finalize.setEnabled(False)

    def _on_ok(self, r: dict):
        self._running = False
        self.progress.hide()
        wrote = bool(r.get("wrote"))
        n = r.get("episodes", 0)
        path = r.get("stats_path", "?")
        if wrote:
            self.status.setText(f"Done. Wrote stats.json for {n} ep.")
            self.status.setStyleSheet("color: #4ec9b0; font-weight: bold;")
            self.log.appendPlainText(f"[finalize] ✅ wrote {path}")
            self.log.appendPlainText(f"  episodes aggregated: {n}")
        else:
            self.status.setText("Nothing to do (0 ep or empty stats).")
            self.status.setStyleSheet("color: #888;")
            self.log.appendPlainText(f"[finalize] no-op: episodes={n}, wrote=False")
        self._refresh_ep_count()

    def _on_fail(self, err: str):
        self._running = False
        self.progress.hide()
        self.status.setText(f"Error: {err}")
        self.status.setStyleSheet("color: #f48771; font-weight: bold;")
        self.log.appendPlainText(f"[finalize] ❌ {err}")
        self._refresh_ep_count()
