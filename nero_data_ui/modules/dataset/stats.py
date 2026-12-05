"""Stats tab:数据集概览 + 三张直方图 + 异常/任务分布."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QListWidget, QListWidgetItem, QGridLayout, QGroupBox, QScrollArea,
)

from nero_data_ui.controllers.dataset_service import DatasetService, EpisodeInfo
from nero_data_ui.app.paths import DATA_ROOT, ensure_data_root
from nero_data_ui.app.theme import COLORS


def _fmt_duration(secs: float) -> str:
    secs = int(secs)
    m, s = divmod(secs, 60)
    return f"{m}m {s}s" if m > 0 else f"{s}s"


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def _dir_size(p: Path) -> int:
    total = 0
    try:
        for f in p.rglob("*"):
            if f.is_file():
                try:
                    total += f.stat().st_size
                except OSError:
                    pass
    except Exception:
        pass
    return total


def _histogram(values, edges):
    """edges 例 [0,5,10,15,20,30,1e9],返回 [count_bin_i] 长度 len(edges)-1."""
    counts = [0] * (len(edges) - 1)
    for v in values:
        for i in range(len(edges) - 1):
            if edges[i] <= v < edges[i + 1]:
                counts[i] += 1
                break
    return counts


def _make_bar_plot(title: str, labels, counts):
    plot = pg.PlotWidget(title=title)
    plot.setBackground(COLORS["plot_bg"])
    plot.getAxis("left").setTextPen(COLORS["plot_axis"])
    plot.getAxis("bottom").setTextPen(COLORS["plot_axis"])
    plot.setMaximumHeight(180)
    xs = list(range(len(counts)))
    bar = pg.BarGraphItem(x=xs, height=counts, width=0.7, brush=COLORS["plot_bar"])
    plot.addItem(bar)
    ax = plot.getAxis("bottom")
    ax.setTicks([list(zip(xs, labels))])
    ymax = max(counts) if counts else 1
    plot.setYRange(0, max(1, ymax + 1))
    return plot


class StatsTab(QWidget):
    """数据集统计面板.

    与 BrowserTab 共享 dataset_dir;切换 dataset 后调 set_dataset_dir 即可刷新.
    点击异常 episode 会 emit jump_to_episode(ep_idx) 让 module 切到 Browser.
    """

    jump_to_episode = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.service = DatasetService()
        self.dataset_dir: Path | None = None
        self.episodes: list[EpisodeInfo] = []

        # 顶部 header
        self.header_label = QLabel("Dataset: (not selected)")
        self.header_label.setStyleSheet("font-size: 14px; font-weight: bold;")
        btn_open = QPushButton("📂 打开 dataset")
        btn_refresh = QPushButton("🔄 刷新")
        btn_open.clicked.connect(self._on_open)
        btn_refresh.clicked.connect(self.refresh)
        top_row = QHBoxLayout()
        top_row.addWidget(self.header_label, 1)
        top_row.addWidget(btn_open)
        top_row.addWidget(btn_refresh)

        # 数字面板
        summary_group = QGroupBox("Summary")
        sg = QGridLayout()
        self.lbl_episodes = QLabel("-")
        self.lbl_duration = QLabel("-")
        self.lbl_frames = QLabel("-")
        self.lbl_disk = QLabel("-")
        for i, (k, v) in enumerate([
            ("Episodes",       self.lbl_episodes),
            ("Total duration", self.lbl_duration),
            ("Total frames",   self.lbl_frames),
            ("Disk usage",     self.lbl_disk),
        ]):
            sg.addWidget(QLabel(k), i, 0)
            v.setStyleSheet("font-family: Consolas, monospace; font-weight: bold;")
            sg.addWidget(v, i, 1)
        summary_group.setLayout(sg)

        # 三张直方图占位
        self.hist_dur = pg.PlotWidget(title="Duration (s)")
        self.hist_diff = pg.PlotWidget(title="Leader-Follower diff mean (deg)")
        self.hist_fps = pg.PlotWidget(title="Actual fps")
        for p in (self.hist_dur, self.hist_diff, self.hist_fps):
            p.setBackground("#1e1e1e")
            p.setMaximumHeight(180)

        hist_row = QHBoxLayout()
        hist_row.addWidget(self.hist_dur, 1)
        hist_row.addWidget(self.hist_diff, 1)
        hist_row.addWidget(self.hist_fps, 1)

        # Issues breakdown
        issues_group = QGroupBox("Issues breakdown")
        ig = QVBoxLayout()
        self.issues_list = QListWidget()
        self.issues_list.itemDoubleClicked.connect(self._on_issue_clicked)
        ig.addWidget(self.issues_list)
        issues_group.setLayout(ig)

        # Task distribution
        task_group = QGroupBox("Task distribution")
        tg = QVBoxLayout()
        self.task_list = QListWidget()
        tg.addWidget(self.task_list)
        task_group.setLayout(tg)

        bottom_row = QHBoxLayout()
        bottom_row.addWidget(issues_group, 1)
        bottom_row.addWidget(task_group, 1)

        # 主 layout(用 scroll 防溢出)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.addLayout(top_row)
        inner_layout.addWidget(summary_group)
        inner_layout.addLayout(hist_row)
        inner_layout.addLayout(bottom_row)
        inner_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    # ---- 数据接口 ----

    def set_dataset_dir(self, path: Path | None):
        """外部(比如 Browser)切 dataset 时调."""
        if path is None:
            self.dataset_dir = None
            self._clear()
            return
        path = Path(path)
        if self.dataset_dir == path:
            return
        self.dataset_dir = path
        self.refresh()

    def refresh(self):
        if self.dataset_dir is None:
            self._clear()
            return
        try:
            self.episodes = self.service.list_episodes(self.dataset_dir)
        except Exception as e:
            self.header_label.setText(f"Dataset: {self.dataset_dir.name} — load error: {e!r}")
            return
        self.header_label.setText(f"Dataset: {self.dataset_dir.name}")
        self._render_summary()
        self._render_histograms()
        self._render_issues()
        self._render_tasks()

    # ---- internals ----

    def _on_open(self):
        ensure_data_root()
        d = QFileDialog.getExistingDirectory(self, "选择 LeRobot dataset 目录", str(DATA_ROOT))
        if not d:
            return
        self.set_dataset_dir(Path(d))

    def _clear(self):
        self.header_label.setText("Dataset: (not selected)")
        for lbl in (self.lbl_episodes, self.lbl_duration, self.lbl_frames, self.lbl_disk):
            lbl.setText("-")
        self.hist_dur.clear()
        self.hist_diff.clear()
        self.hist_fps.clear()
        self.issues_list.clear()
        self.task_list.clear()

    def _render_summary(self):
        n = len(self.episodes)
        n_ok = sum(1 for e in self.episodes if e.status == "ok")
        n_warn = sum(1 for e in self.episodes if e.status == "warning")
        n_bad = sum(1 for e in self.episodes if e.status == "bad")
        total_dur = sum(e.duration for e in self.episodes)
        total_frames = sum(e.n_frames for e in self.episodes)
        disk = _dir_size(self.dataset_dir) if self.dataset_dir else 0
        self.lbl_episodes.setText(f"{n}  ({n_ok} ok, {n_warn} warn, {n_bad} bad)")
        self.lbl_duration.setText(_fmt_duration(total_dur))
        self.lbl_frames.setText(f"{total_frames:,}")
        self.lbl_disk.setText(_human_size(disk))

    def _render_histograms(self):
        durations = [e.duration for e in self.episodes]
        diffs = [e.qpos_action_diff_mean for e in self.episodes]
        fpss = [e.actual_fps for e in self.episodes]

        # duration
        dur_edges = [0, 5, 10, 15, 20, 30, 1e9]
        dur_labels = ["0-5", "5-10", "10-15", "15-20", "20-30", "30+"]
        self._replace_plot(self.hist_dur, "Duration (s)", dur_labels, _histogram(durations, dur_edges))

        # diff
        diff_edges = [0, 1, 2, 5, 1e9]
        diff_labels = ["0-1°", "1-2°", "2-5°", "5+°"]
        self._replace_plot(self.hist_diff, "L-F diff mean (deg)",
                           diff_labels, _histogram(diffs, diff_edges))

        # fps
        fps_edges = [0, 25, 28, 30, 1e9]
        fps_labels = ["0-25", "25-28", "28-30", "30+"]
        self._replace_plot(self.hist_fps, "Actual fps",
                           fps_labels, _histogram(fpss, fps_edges))

    def _replace_plot(self, plot: pg.PlotWidget, title, labels, counts):
        plot.clear()
        plot.setTitle(title, color="#d4d4d4")
        plot.getAxis("left").setTextPen("#d4d4d4")
        plot.getAxis("bottom").setTextPen("#d4d4d4")
        xs = list(range(len(counts)))
        bar = pg.BarGraphItem(x=xs, height=counts, width=0.7, brush="#4ea8de")
        plot.addItem(bar)
        plot.getAxis("bottom").setTicks([list(zip(xs, labels))])
        ymax = max(counts) if counts else 1
        plot.setYRange(0, max(1, ymax + 1))

    def _render_issues(self):
        """按 issue 类型(去掉 =xxx 后缀)分组."""
        self.issues_list.clear()
        by_type: dict[str, list[EpisodeInfo]] = defaultdict(list)
        for ep in self.episodes:
            for raw in ep.issues:
                key = raw.split("=", 1)[0]
                by_type[key].append(ep)

        if not by_type:
            it = QListWidgetItem("✅ No issues")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.issues_list.addItem(it)
            return

        bad_icon = {"TOO_SHORT": "❌", "TOO_LONG": "⚠️", "MISSING_PARQUET": "❌",
                    "LOW_FPS": "⚠️", "HIGH_DIFF_MEAN": "⚠️"}
        for key, eps in sorted(by_type.items()):
            icon = bad_icon.get(key, "⚠️")
            header = QListWidgetItem(f"{icon}  {key}  {len(eps)} episodes")
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            self.issues_list.addItem(header)
            for ep in eps:
                child = QListWidgetItem(f"    • {ep.alias}  (ep#{ep.ep_idx})")
                child.setData(Qt.ItemDataRole.UserRole, ep.ep_idx)
                self.issues_list.addItem(child)

    def _on_issue_clicked(self, item: QListWidgetItem):
        ep_idx = item.data(Qt.ItemDataRole.UserRole)
        if ep_idx is None:
            return
        self.jump_to_episode.emit(int(ep_idx))

    def _render_tasks(self):
        self.task_list.clear()
        c = Counter(e.task for e in self.episodes)
        if not c:
            it = QListWidgetItem("(no task)")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.task_list.addItem(it)
            return
        for task, n in c.most_common():
            self.task_list.addItem(f'  "{task}"   {n} episodes')
