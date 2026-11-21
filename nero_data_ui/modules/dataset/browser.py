"""Browser tab:episode 列表 + 内嵌 replay + 改名/删除."""
from pathlib import Path
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QListWidget,
    QListWidgetItem, QSplitter, QFileDialog, QInputDialog, QMessageBox,
    QProgressDialog,
)
from nero_data_ui.controllers.dataset_service import (
    DatasetService, EpisodeInfo, DatasetRewriteLockedError,
)
from nero_data_ui.controllers.recorder_controller import RecState
from nero_data_ui.modules.dataset.replay_widget import ReplayWidget
from nero_data_ui.app.paths import DATA_ROOT, ensure_data_root


class _DeleteEpisodeThread(QThread):
    """后台执行 delete_episode(重写 meta 涉及多文件 IO,UI 不能阻塞).

    完成发 finished_ok 信号,失败发 failed(异常文本)."""

    finished_ok = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, service: DatasetService, dataset_dir: Path, ep_idx: int):
        super().__init__()
        self._service = service
        self._dataset_dir = dataset_dir
        self._ep_idx = ep_idx

    def run(self):
        try:
            self._service.delete_episode(self._dataset_dir, self._ep_idx)
            self.finished_ok.emit()
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


_STATUS_DOT = {"ok": "🟢", "warning": "🟡", "bad": "🔴"}


class DatasetBrowserTab(QWidget):
    def __init__(self, recorder=None):
        """recorder: RecorderController(可选)。

        P0-2: 删 ep 后若打开的 dataset 与 recorder.dataset_dir 一致,
        调 recorder.set_dataset 强制扔掉缓存的 LeRobotDataset,下次 SAVE
        会按盘上重新算好的 meta 懒加载,next_idx 不会错位。
        """
        super().__init__()
        self.service = DatasetService()
        self.recorder = recorder
        self.dataset_dir: Path | None = None
        self.episodes: list[EpisodeInfo] = []

        # 顶部 header
        self.header_label = QLabel("Dataset: (not selected)")
        self.summary_label = QLabel("Summary: -")
        btn_open = QPushButton("📂 打开")
        btn_refresh = QPushButton("🔄 刷新")
        btn_open.clicked.connect(self._on_open)
        btn_refresh.clicked.connect(self._refresh)
        top_row = QHBoxLayout()
        top_row.addWidget(self.header_label, 1)
        top_row.addWidget(btn_open)
        top_row.addWidget(btn_refresh)

        # 左 episode 列表
        self.list_widget = QListWidget()
        self.list_widget.setMinimumWidth(220)
        self.list_widget.currentRowChanged.connect(self._on_select)

        # 右 detail + replay
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.detail_alias_label = QLabel("(no episode selected)")
        self.detail_alias_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        self.detail_meta_label = QLabel("")
        self.detail_meta_label.setStyleSheet("color: #aaa;")
        btn_rename = QPushButton("✏ 改名")
        btn_delete = QPushButton("🗑 删除")
        btn_fullscreen = QPushButton("▶ 全屏")
        btn_rename.clicked.connect(self._on_rename)
        btn_delete.clicked.connect(self._on_delete)
        btn_fullscreen.clicked.connect(self._on_fullscreen)
        action_row = QHBoxLayout()
        action_row.addWidget(btn_rename)
        action_row.addWidget(btn_delete)
        action_row.addWidget(btn_fullscreen)
        action_row.addStretch(1)

        self.replay = ReplayWidget()

        right_layout.addWidget(self.detail_alias_label)
        right_layout.addWidget(self.detail_meta_label)
        right_layout.addLayout(action_row)
        right_layout.addWidget(self.replay, 1)

        # splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.list_widget)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        # 主 layout
        layout = QVBoxLayout(self)
        layout.addLayout(top_row)
        layout.addWidget(self.summary_label)
        layout.addWidget(splitter, 1)

    def _on_open(self):
        ensure_data_root()
        d = QFileDialog.getExistingDirectory(self, "选择 LeRobot dataset 目录", str(DATA_ROOT))
        if not d:
            return
        self.dataset_dir = Path(d)
        self._refresh()

    def _refresh(self):
        if self.dataset_dir is None:
            return
        try:
            self.episodes = self.service.list_episodes(self.dataset_dir)
            summary = self.service.get_summary(self.dataset_dir)
        except DatasetRewriteLockedError as e:
            self.episodes = []
            self.list_widget.clear()
            self.header_label.setText(f"Dataset: {self.dataset_dir.name}  ⚠️ 上次删除未完成")
            self.summary_label.setText("Summary: — (lock 未释放)")
            QMessageBox.critical(
                self, "Dataset 删除未完成",
                f"{e}\n\n请检查 dataset 一致性 / 从备份恢复后,手动删除 "
                f".rewriting.lock 文件再重新打开."
            )
            return
        self.header_label.setText(f"Dataset: {self.dataset_dir.name}")
        self.summary_label.setText(
            f"Summary: {summary['n_episodes']} ep  "
            f"{summary['n_ok']} ✅  {summary['n_warning']} ⚠️  {summary['n_bad']} ❌  "
            f"total {summary['total_duration_s']:.1f}s"
        )
        # 重画列表
        self.list_widget.clear()
        for ep in self.episodes:
            dot = _STATUS_DOT.get(ep.status, "⚫")
            item = QListWidgetItem(f"{dot}  {ep.alias}  {ep.duration:.1f}s")
            item.setData(Qt.ItemDataRole.UserRole, ep.ep_idx)
            self.list_widget.addItem(item)
        if self.episodes:
            self.list_widget.setCurrentRow(0)

    def _current_episode(self) -> EpisodeInfo | None:
        row = self.list_widget.currentRow()
        if row < 0 or row >= len(self.episodes):
            return None
        return self.episodes[row]

    def _on_select(self, row: int):
        ep = self._current_episode()
        if ep is None:
            self.detail_alias_label.setText("(no episode)")
            self.detail_meta_label.setText("")
            return
        self.detail_alias_label.setText(ep.alias)
        self.detail_meta_label.setText(
            f"LeRobot ep#{ep.ep_idx}  task: {ep.task}\n"
            f"{ep.n_frames} frames  {ep.duration:.1f}s  fps {ep.actual_fps:.1f}  "
            f"L-F diff mean {ep.qpos_action_diff_mean:.2f}°"
            + (f"   ⚠️ {' '.join(ep.issues)}" if ep.issues else "")
        )
        self.replay.load_episode(ep.parquet_path, ep.mp4_wrist_path, ep.mp4_high_path)

    def _on_rename(self):
        ep = self._current_episode()
        if ep is None:
            return
        new_name, ok = QInputDialog.getText(
            self, "改名", "新 alias:", text=ep.alias
        )
        if not ok or not new_name.strip():
            return
        try:
            self.service.set_alias(self.dataset_dir, ep.ep_idx, new_name.strip())
            self._refresh()
        except ValueError as e:
            QMessageBox.warning(self, "改名失败", str(e))

    def _on_delete(self):
        ep = self._current_episode()
        if ep is None:
            return
        # B2 follow-up: recorder 若正在用同一 dataset 且非 IDLE(PAUSED/SAVE_FAILED
        # 也可达,因为 sidebar 始终能切),删 ep 会让内存 meta 与盘上撕裂,
        # 下次 SAVE 用旧 next_idx 直接覆写或跳号。拦住。
        if (self.recorder is not None and self.dataset_dir is not None
                and getattr(self.recorder, "dataset_dir", None) is not None
                and Path(self.dataset_dir).resolve() == Path(self.recorder.dataset_dir).resolve()
                and self.recorder.state() != RecState.IDLE):
            QMessageBox.warning(
                self, "无法删除",
                "recorder 正在使用此 dataset(非 IDLE 状态)。\n请先 SAVE 或 DISCARD 当前 episode 再删除。",
            )
            return
        ans = QMessageBox.question(
            self, "确认删除",
            f"确定真删除 {ep.alias} (LeRobot ep#{ep.ep_idx})?\n"
            f"会删除 parquet + mp4 + alias,后续 episode 会重新 index(无法 undo).\n"
            f"meta/episodes.jsonl / meta/info.json / meta/episodes_stats.jsonl 同步更新.\n"
            f"删完后若已生成 stats.json,需重新 finalize 才能训练.",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        # 释放 ReplayWidget 持有的 cv2.VideoCapture 句柄,否则 Windows
        # 上 mp4 unlink 会 PermissionError(B4 fix).
        try:
            self.replay.stop()
            self.replay._release()
        except Exception:
            pass

        # 后台 QThread 执行真删 + 重写 meta(可能涉及多文件 IO,UI 不能阻塞)
        total = len(self.episodes)
        following = max(0, total - 1 - self.list_widget.currentRow())
        msg = f"正在删除 ep#{ep.ep_idx} 并重写后续 {following} 条 ep 的 index..."
        dlg = QProgressDialog(msg, "", 0, 0, self)
        dlg.setWindowTitle("删除 episode")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setCancelButton(None)  # 中途取消会留半个 dataset,禁用
        dlg.setMinimumDuration(0)
        dlg.show()

        thread = _DeleteEpisodeThread(self.service, self.dataset_dir, ep.ep_idx)
        result: dict = {"ok": False, "err": ""}

        def _on_ok():
            result["ok"] = True
            dlg.close()

        def _on_fail(msg: str):
            result["ok"] = False
            result["err"] = msg
            dlg.close()

        thread.finished_ok.connect(_on_ok)
        thread.failed.connect(_on_fail)
        thread.start()

        # 阻塞等 dialog 关闭(WindowModal 已阻塞 input)— exec 等到 dlg.close()
        dlg.exec()
        thread.wait()

        if not result["ok"]:
            QMessageBox.warning(
                self, "删除失败",
                f"{result['err']}\n\n如果有 .rewriting.lock 残留,dataset 已损坏,"
                f"下次打开会拒载.请从备份恢复或手动修复后删除 lock 文件."
            )
        else:
            # P0-2: 删 ep 重写了 meta(episodes.jsonl / info.json / stats.jsonl)。
            # 若当前 browser 打开的 dataset 正是 recorder 在用的 dataset_dir,
            # recorder._recorder.ds.meta 还是旧的(内存缓存),下次 SAVE 的
            # next_idx 会与盘上 total_episodes 错位 → 写出 ep_idx 重复或跳号。
            # 强制 recorder.set_dataset 把 _recorder 清成 None,下次 add_frame/save
            # 会按盘上现状懒加载,自然对齐。
            # 注:recorder.set_dataset 内部只在 IDLE 才接受 — 这里若 recorder 仍
            # 在 RECORDING/PAUSED/SAVING/SAVE_FAILED 等状态,调用会 no-op,所以
            # delete 完不会破坏正在跑的录制。但用户既然能进 Browser 删 ep,
            # 通常不会同时在录制(单实例 UI + 主进程只有一个 recorder)。
            try:
                rec = self.recorder
                rec_dir = getattr(rec, "dataset_dir", None) if rec is not None else None
                if rec is not None and rec_dir is not None and self.dataset_dir is not None:
                    same = Path(self.dataset_dir).resolve() == Path(rec_dir).resolve()
                    if same:
                        rec.set_dataset(rec.dataset_dir, rec.task)
            except Exception as e:
                print(f"[browser._on_delete recorder resync] {e!r}")
        self._refresh()

    def _on_fullscreen(self):
        ep = self._current_episode()
        if ep is None:
            return
        # 弹独立窗口
        from PyQt6.QtWidgets import QDialog
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Replay — {ep.alias}")
        dlg.resize(1280, 800)
        layout = QVBoxLayout(dlg)
        w = ReplayWidget()
        w.load_episode(ep.parquet_path, ep.mp4_wrist_path, ep.mp4_high_path)
        layout.addWidget(w)
        dlg.exec()
