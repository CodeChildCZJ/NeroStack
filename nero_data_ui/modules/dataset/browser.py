"""Browser tab:episode 列表 + 内嵌 replay + 改名/删除."""
from pathlib import Path
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QListWidget,
    QListWidgetItem, QSplitter, QFileDialog, QInputDialog, QMessageBox,
    QProgressDialog, QComboBox,
)
from nero_data_ui.controllers.dataset_service import (
    DatasetService, EpisodeInfo, DatasetRewriteLockedError,
)
from nero_data_ui.controllers.recorder_controller import RecState
from nero_data_ui.modules.dataset.replay_widget import ReplayWidget
from nero_data_ui.app.paths import DATA_ROOT, ensure_data_root


class _DatasetLoadThread(QThread):
    """后台加载数据集列表 + 扫描目录，避免切换大数据集（如 100 条 parquet）时卡死 UI."""

    loaded = pyqtSignal(int, object, str, list, dict)   # gen, dataset_dir, fmt, episodes, summary
    locked = pyqtSignal(int, object, str)               # gen, dataset_dir, err
    failed = pyqtSignal(int, object, str)               # gen, dataset_dir, err

    def __init__(self, service: DatasetService, dataset_dir: Path, gen: int, parent=None):
        super().__init__(parent)
        self._service = service
        self._dataset_dir = Path(dataset_dir)
        self._gen = int(gen)

    def run(self):
        ds = self._dataset_dir
        try:
            fmt = self._service.detect_format(ds)
            if fmt == "empty":
                children = self._service.discover_datasets(ds)
                if children:
                    ds = children[0][0]
                    fmt = children[0][1]
            eps = self._service.list_episodes(ds)
            summary = self._service.summarize_episodes(eps)
            self.loaded.emit(self._gen, ds, fmt, eps, summary)
        except DatasetRewriteLockedError as e:
            self.locked.emit(self._gen, ds, str(e))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(self._gen, ds, f"{type(e).__name__}: {e}")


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
        self._load_gen: int = 0
        self._load_threads: list[_DatasetLoadThread] = []
        self._combo_populated: bool = False

        # 顶部 header + 快速切换下拉框（自动发现 raw 和 LeRobot 数据集）
        self.header_label = QLabel("未选择数据集")
        self.header_label.setStyleSheet("font-size: 14px; font-weight: 600;")
        self.header_label.setVisible(False)
        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(280)
        self.dataset_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.dataset_combo.currentIndexChanged.connect(self._on_combo_changed)
        self.format_badge = QLabel("")
        self.format_badge.setObjectName("pillBadge")
        self.format_badge.setVisible(False)
        self.summary_label = QLabel("摘要: -")
        self.summary_label.setObjectName("mutedText")
        btn_open = QPushButton("打开目录")
        btn_refresh = QPushButton("刷新")
        for b in (btn_open, btn_refresh):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_open.clicked.connect(self._on_open)
        btn_refresh.clicked.connect(self._on_refresh_clicked)
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        top_row.addWidget(QLabel("数据集"))
        top_row.addWidget(self.dataset_combo, 1)
        top_row.addWidget(self.format_badge)
        top_row.addWidget(btn_open)
        top_row.addWidget(btn_refresh)

        # 左 episode 列表
        self.list_widget = QListWidget()
        self.list_widget.setObjectName("episodeList")
        self.list_widget.setMinimumWidth(230)
        self.list_widget.currentRowChanged.connect(self._on_select)

        # 右 detail + replay
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 0, 0, 0)

        self.detail_alias_label = QLabel("请选择一条 episode")
        self.detail_alias_label.setStyleSheet("font-size: 14px; font-weight: 600;")
        self.detail_meta_label = QLabel("")
        self.detail_meta_label.setObjectName("mutedText")
        btn_rename = QPushButton("改名")
        btn_delete = QPushButton("删除")
        btn_fullscreen = QPushButton("全屏回放")
        for b in (btn_rename, btn_delete, btn_fullscreen):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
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

    def _format_dataset_label(self, p: Path, fmt: str) -> str:
        tag = "[RAW]" if fmt == "agilex_raw8" else ("[LeRobot]" if fmt == "lerobot" else "[空]")
        try:
            rel = str(p.resolve().relative_to(DATA_ROOT.resolve())).replace("\\", "/")
        except Exception:
            rel = "/".join(p.parts[-2:]) if len(p.parts) >= 2 else str(p)
        return f"{tag}  {rel}"

    def _populate_dataset_combo(self, extra_roots: list[Path] | None = None):
        """扫描 DATA_ROOT (以及当前选定目录) 下所有 raw / LeRobot 数据集填充下拉框。"""
        discovered: dict[str, tuple[Path, str]] = {}
        roots = [DATA_ROOT] + list(extra_roots or [])
        for r in roots:
            if r is None or not Path(r).exists():
                continue
            for p, fmt in self.service.discover_datasets(Path(r)):
                discovered[str(p.resolve())] = (p, fmt)
        if self.dataset_dir is not None and self.dataset_dir.exists():
            key = str(self.dataset_dir.resolve())
            if key not in discovered:
                discovered[key] = (self.dataset_dir, self.service.detect_format(self.dataset_dir))

        items = sorted(
            discovered.values(),
            key=lambda it: (0 if it[1] == "agilex_raw8" else 1, str(it[0]).lower()),
        )
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        cur_key = str(self.dataset_dir.resolve()) if (self.dataset_dir and self.dataset_dir.exists()) else ""
        sel_idx = -1
        for i, (p, fmt) in enumerate(items):
            self.dataset_combo.addItem(self._format_dataset_label(p, fmt), str(p))
            if str(p.resolve()) == cur_key:
                sel_idx = i
        if sel_idx >= 0:
            self.dataset_combo.setCurrentIndex(sel_idx)
        elif items and self.dataset_dir is None:
            self.dataset_dir = items[0][0]
            self.dataset_combo.setCurrentIndex(0)
        self.dataset_combo.blockSignals(False)

    def _on_combo_changed(self, idx: int):
        if idx < 0:
            return
        data = self.dataset_combo.itemData(idx)
        if not data:
            return
        chosen = Path(data)
        if self.dataset_dir is None or chosen.resolve() != self.dataset_dir.resolve():
            self.dataset_dir = chosen
            self._refresh_async(rescan=False)

    def _on_refresh_clicked(self):
        self._refresh_async(rescan=True)

    def _on_open(self):
        ensure_data_root()
        raw_root = DATA_ROOT / "raw"
        start_dir = self.dataset_dir if (self.dataset_dir and self.dataset_dir.exists()) else (
            raw_root if raw_root.exists() else DATA_ROOT
        )
        d = QFileDialog.getExistingDirectory(self, "选择数据集目录 (支持 raw 批次目录 / 父目录 / LeRobot)", str(start_dir))
        if not d:
            return
        chosen = Path(d)
        if self.service.detect_format(chosen) == "empty":
            children = self.service.discover_datasets(chosen)
            if children:
                self.dataset_dir = children[0][0]
                self._populate_dataset_combo(extra_roots=[chosen])
                self._refresh_async(rescan=False)
                return
        self.dataset_dir = chosen
        self._populate_dataset_combo(extra_roots=[chosen.parent])
        self._refresh_async(rescan=False)

    def _refresh_async(self, rescan: bool = False):
        """异步加载当前 dataset_dir，主线程不卡顿；连续切换时旧结果按 generation 丢弃。"""
        if rescan or not self._combo_populated:
            self._populate_dataset_combo()
            self._combo_populated = True
        if self.dataset_dir is None:
            return
        self._load_gen += 1
        gen = self._load_gen
        self.replay.stop()
        self.summary_label.setText(f"正在加载 {self.dataset_dir.name} ...")
        self.list_widget.clear()
        self.detail_alias_label.setText("正在读取 episode 列表...")
        self.detail_meta_label.setText(str(self.dataset_dir))

        t = _DatasetLoadThread(self.service, self.dataset_dir, gen, parent=self)
        t.loaded.connect(self._on_async_loaded)
        t.locked.connect(self._on_async_locked)
        t.failed.connect(self._on_async_failed)
        t.finished.connect(lambda _t=t: self._cleanup_load_thread(_t))
        self._load_threads.append(t)
        t.start()

    def _cleanup_load_thread(self, t: _DatasetLoadThread):
        try:
            self._load_threads.remove(t)
        except ValueError:
            pass
        t.deleteLater()

    def _on_async_loaded(self, gen: int, ds: Path, fmt: str, eps: list, summary: dict):
        if gen != self._load_gen:
            return
        if self.dataset_dir is None or ds.resolve() != self.dataset_dir.resolve():
            self.dataset_dir = ds
            self._populate_dataset_combo(extra_roots=[ds.parent])
        self._apply_loaded_episodes(fmt, eps, summary)

    def _on_async_locked(self, gen: int, ds: Path, err: str):
        if gen != self._load_gen:
            return
        self.episodes = []
        self.list_widget.clear()
        self.header_label.setText(f"Dataset: {ds.name}  ⚠ 上次删除未完成")
        self.summary_label.setText("Summary: — (lock 未释放)")
        QMessageBox.critical(
            self, "Dataset 删除未完成",
            f"{err}\n\n请检查 dataset 一致性 / 从备份恢复后,手动删除 "
            f".rewriting.lock 文件再重新打开."
        )

    def _on_async_failed(self, gen: int, ds: Path, err: str):
        if gen != self._load_gen:
            return
        self.episodes = []
        self.list_widget.clear()
        self.summary_label.setText(f"加载失败: {err}")
        self.detail_alias_label.setText("加载失败")
        self.detail_meta_label.setText(err)

    def _apply_loaded_episodes(self, fmt: str, eps: list, summary: dict):
        self.episodes = eps
        self.header_label.setText(str(self.dataset_dir.name) if self.dataset_dir else "-")
        self.header_label.setToolTip(str(self.dataset_dir) if self.dataset_dir else "")
        fmt_label = {"agilex_raw8": "B 格式 · agilex_raw8", "lerobot": "LeRobot"}.get(fmt, "空目录")
        self.format_badge.setText(fmt_label)
        self.format_badge.setVisible(True)
        self.summary_label.setText(
            f"共 {summary['n_episodes']} 条  ·  正常 {summary['n_ok']}  ·  "
            f"告警 {summary['n_warning']}  ·  异常 {summary['n_bad']}  ·  "
            f"总时长 {summary['total_duration_s']:.1f}s"
        )
        self.list_widget.clear()
        for ep in self.episodes:
            dot = _STATUS_DOT.get(ep.status, "⚫")
            item = QListWidgetItem(f"{dot}  {ep.alias}   {ep.duration:.1f}s")
            item.setData(Qt.ItemDataRole.UserRole, ep.ep_idx)
            self.list_widget.addItem(item)
        if self.episodes:
            self.list_widget.setCurrentRow(0)
        else:
            self.detail_alias_label.setText("暂无 episode")
            self.detail_meta_label.setText("该目录下还没有已保存的录制数据")
            self.replay.stop()
            self.replay._release()
            self.replay.cam_wrist.clear_preview("暂无画面")
            self.replay.cam_high.clear_preview("暂无画面")

    def _refresh(self, rescan: bool = True):
        if rescan or not self._combo_populated:
            self._populate_dataset_combo()
            self._combo_populated = True
        if self.dataset_dir is None:
            return
        fmt = self.service.detect_format(self.dataset_dir)
        if fmt == "empty":
            children = self.service.discover_datasets(self.dataset_dir)
            if children:
                self.dataset_dir = children[0][0]
                fmt = children[0][1]
                self._populate_dataset_combo(extra_roots=[self.dataset_dir.parent])
        try:
            eps = self.service.list_episodes(self.dataset_dir)
            summary = self.service.summarize_episodes(eps)
        except DatasetRewriteLockedError as e:
            self._on_async_locked(self._load_gen, self.dataset_dir, str(e))
            return
        self._apply_loaded_episodes(fmt, eps, summary)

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
        fmt_tag = "B 格式" if ep.format == "agilex_raw8" else "LeRobot"
        diff_part = (
            f"  ·  主从均值差 {ep.qpos_action_diff_mean:.2f}°"
            if (ep.format != "agilex_raw8" or ep.qpos_action_diff_mean > 0.0)
            else ""
        )
        self.detail_meta_label.setText(
            f"{fmt_tag} ep#{ep.ep_idx}  ·  任务: {ep.task}\n"
            f"{ep.n_frames} 帧  ·  {ep.duration:.1f}s  ·  {ep.actual_fps:.1f} fps{diff_part}"
            + (f"   ⚠ {' '.join(ep.issues)}" if ep.issues else "")
        )
        self.replay.load_episode_info(ep)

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
        if ep.format == "agilex_raw8":
            confirm_text = (
                f"确定永久删除 {ep.alias} (episode_{ep.ep_idx})?\n\n"
                f"会直接删除 episode_{ep.ep_idx}/ 目录并从 realstack_episodes.jsonl 移除记录（不可恢复）。"
            )
            progress_msg = f"正在删除 episode_{ep.ep_idx}..."
        else:
            following = max(0, len(self.episodes) - 1 - self.list_widget.currentRow())
            confirm_text = (
                f"确定真删除 {ep.alias} (LeRobot ep#{ep.ep_idx})?\n"
                f"会删除 parquet + mp4 + alias，后续 episode 会重新 index（不可恢复）。"
            )
            progress_msg = f"正在删除 ep#{ep.ep_idx} 并重写后续 {following} 条 ep 的 index..."
        ans = QMessageBox.question(self, "确认删除", confirm_text)
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            self.replay.stop()
            self.replay._release()
        except Exception:
            pass

        dlg = QProgressDialog(progress_msg, "", 0, 0, self)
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
        w.load_episode_info(ep)
        layout.addWidget(w)
        dlg.exec()
