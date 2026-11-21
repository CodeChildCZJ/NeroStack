"""Exporter tab — 把 LeRobot dataset 打包成 zip / tar.gz.

简化:Episodes 自选先不做,全选;format 提供 zip / tar.gz.
后台 QThread 跑压缩 + 进度通过 pyqtSignal 发到 UI.
"""
import os
import tarfile
import zipfile
from pathlib import Path

from PyQt6.QtCore import Qt, QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFileDialog,
    QRadioButton, QButtonGroup, QProgressBar, QMessageBox, QGroupBox,
    QFormLayout, QLineEdit,
)

from nero_data_ui.app.paths import DATA_ROOT, ensure_data_root


# ---- helpers ----

def _gather_files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


# ---- Worker ----

class ExportWorker(QObject):
    progress = pyqtSignal(int, int)   # done, total
    status = pyqtSignal(str)
    finished = pyqtSignal(str)        # final out path
    error = pyqtSignal(str)

    def __init__(self, src: Path, out: Path, fmt: str):
        super().__init__()
        self.src = Path(src)
        self.out = Path(out)
        self.fmt = fmt           # 'zip' | 'tar.gz'
        self._stop = False

    def run(self):
        try:
            files = _gather_files(self.src)
            total = len(files)
            if total == 0:
                self.error.emit("源目录为空")
                return
            self.out.parent.mkdir(parents=True, exist_ok=True)

            if self.fmt == "zip":
                self._make_zip(files, total)
            elif self.fmt == "tar.gz":
                self._make_tar(files, total)
            else:
                self.error.emit(f"unknown format: {self.fmt}")
                return
            self.finished.emit(str(self.out))
        except Exception as e:
            self.error.emit(repr(e))

    def stop(self):
        self._stop = True

    def _arcname(self, p: Path) -> str:
        return str(p.relative_to(self.src.parent))

    def _make_zip(self, files, total):
        self.status.emit(f"compressing zip ({total} files) ...")
        with zipfile.ZipFile(self.out, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, f in enumerate(files, 1):
                if self._stop:
                    self.error.emit("cancelled")
                    return
                zf.write(f, arcname=self._arcname(f))
                self.progress.emit(i, total)

    def _make_tar(self, files, total):
        self.status.emit(f"compressing tar.gz ({total} files) ...")
        with tarfile.open(self.out, "w:gz") as tf:
            for i, f in enumerate(files, 1):
                if self._stop:
                    self.error.emit("cancelled")
                    return
                tf.add(f, arcname=self._arcname(f))
                self.progress.emit(i, total)


# ---- Tab ----

class ExporterTab(QWidget):
    def __init__(self):
        super().__init__()
        self._thread: QThread | None = None
        self._worker: ExportWorker | None = None
        self.src_dir: Path | None = None

        # source
        src_group = QGroupBox("Source dataset")
        sg = QHBoxLayout()
        self.le_src = QLineEdit()
        self.le_src.setReadOnly(True)
        btn_src = QPushButton("📂 选择 dataset")
        btn_src.clicked.connect(self._pick_src)
        sg.addWidget(self.le_src, 1)
        sg.addWidget(btn_src)
        src_group.setLayout(sg)

        self.lbl_eps = QLabel("Episodes: (no dataset selected)")
        self.lbl_size = QLabel("Estimated size: -")

        # format
        fmt_group = QGroupBox("Format")
        fg = QHBoxLayout()
        self.rb_zip = QRadioButton("LeRobot zip")
        self.rb_tar = QRadioButton("Tar.gz")
        self.rb_zip.setChecked(True)
        self.fmt_grp = QButtonGroup(self)
        self.fmt_grp.addButton(self.rb_zip, 0)
        self.fmt_grp.addButton(self.rb_tar, 1)
        fg.addWidget(self.rb_zip)
        fg.addWidget(self.rb_tar)
        fg.addStretch(1)
        fmt_group.setLayout(fg)

        # output
        out_group = QGroupBox("Output")
        og = QHBoxLayout()
        self.le_out = QLineEdit()
        btn_out = QPushButton("📂 选择输出文件")
        btn_out.clicked.connect(self._pick_out)
        og.addWidget(self.le_out, 1)
        og.addWidget(btn_out)
        out_group.setLayout(og)

        # action
        self.btn_export = QPushButton("📦 Export")
        self.btn_export.clicked.connect(self._start_export)
        self.btn_cancel = QPushButton("✋ Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)

        action_row = QHBoxLayout()
        action_row.addWidget(self.btn_export)
        action_row.addWidget(self.btn_cancel)
        action_row.addStretch(1)

        self.progress = QProgressBar()
        self.progress.setMaximum(100)
        self.lbl_status = QLabel("Status: idle")
        self.lbl_status.setStyleSheet("font-family: Consolas, monospace;")

        layout = QVBoxLayout(self)
        layout.addWidget(src_group)
        layout.addWidget(self.lbl_eps)
        layout.addWidget(self.lbl_size)
        layout.addWidget(fmt_group)
        layout.addWidget(out_group)
        layout.addLayout(action_row)
        layout.addWidget(self.progress)
        layout.addWidget(self.lbl_status)
        layout.addStretch(1)

        # 默认输出后缀联动
        self.rb_zip.toggled.connect(self._sync_out_ext)
        self.rb_tar.toggled.connect(self._sync_out_ext)

    # ---- 生命周期 ----

    def on_enter(self):
        pass

    def on_leave(self):
        # 不取消正在进行的 export(后台继续 ok)
        pass

    # ---- ui handlers ----

    def _pick_src(self):
        ensure_data_root()
        d = QFileDialog.getExistingDirectory(self, "选择 dataset 目录", str(DATA_ROOT))
        if not d:
            return
        self.src_dir = Path(d)
        self.le_src.setText(d)
        self._refresh_summary()
        # 自动出一个默认 output 路径
        self._auto_default_out()

    def _refresh_summary(self):
        if self.src_dir is None:
            self.lbl_eps.setText("Episodes: (no dataset selected)")
            self.lbl_size.setText("Estimated size: -")
            return
        # 数 parquet 当 episode 数
        try:
            eps = list((self.src_dir / "data").rglob("episode_*.parquet"))
        except Exception:
            eps = []
        files = _gather_files(self.src_dir)
        raw = sum(f.stat().st_size for f in files if f.is_file())
        # 简单估算:zip ≈ 50% (主要是 mp4 没压缩空间),tar.gz 类似
        est = int(raw * 0.55)
        self.lbl_eps.setText(f"Episodes: ✓ all {len(eps)} episodes")
        self.lbl_size.setText(
            f"Estimated size: ~{_human_size(est)}  (raw {_human_size(raw)}, {len(files)} files)"
        )

    def _sync_out_ext(self):
        cur = self.le_out.text().strip()
        if not cur:
            return
        p = Path(cur)
        stem = p.name
        # 剥旧扩展
        for sfx in (".tar.gz", ".tgz", ".zip"):
            if stem.lower().endswith(sfx):
                stem = stem[: -len(sfx)]
                break
        new_ext = ".zip" if self.rb_zip.isChecked() else ".tar.gz"
        self.le_out.setText(str(p.with_name(stem + new_ext)))

    def _auto_default_out(self):
        if self.src_dir is None:
            return
        ext = ".zip" if self.rb_zip.isChecked() else ".tar.gz"
        name = self.src_dir.name + ext
        out = DATA_ROOT.parent / "exports" / name
        self.le_out.setText(str(out))

    def _pick_out(self):
        ext = "zip" if self.rb_zip.isChecked() else "tar.gz"
        filt = "Zip (*.zip)" if ext == "zip" else "Tarball (*.tar.gz)"
        start = self.le_out.text() or str(DATA_ROOT.parent / "exports")
        f, _ = QFileDialog.getSaveFileName(self, "输出文件", start, filt)
        if f:
            self.le_out.setText(f)

    # ---- export ----

    def _start_export(self):
        if self.src_dir is None:
            QMessageBox.warning(self, "缺少 source", "请先选择 source dataset")
            return
        out = self.le_out.text().strip()
        if not out:
            QMessageBox.warning(self, "缺少 output", "请填写输出文件路径")
            return
        if self._thread is not None:
            return
        fmt = "zip" if self.rb_zip.isChecked() else "tar.gz"
        self.progress.setValue(0)
        self.lbl_status.setText("Status: starting ...")
        self.btn_export.setEnabled(False)
        self.btn_cancel.setEnabled(True)

        self._thread = QThread(self)
        self._worker = ExportWorker(self.src_dir, Path(out), fmt)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.status.connect(self._on_status)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._cleanup)
        self._worker.error.connect(self._cleanup)
        self._thread.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.stop()
        self.lbl_status.setText("Status: cancelling ...")

    def _on_progress(self, done: int, total: int):
        pct = int(done * 100 / max(1, total))
        self.progress.setValue(min(100, pct))
        self.lbl_status.setText(f"Status: {done}/{total} files")

    def _on_status(self, msg: str):
        self.lbl_status.setText(f"Status: {msg}")

    def _on_finished(self, out_path: str):
        self.progress.setValue(100)
        try:
            size = Path(out_path).stat().st_size
            self.lbl_status.setText(f"Status: ✅ done — {_human_size(size)}")
        except Exception:
            self.lbl_status.setText(f"Status: ✅ done — {out_path}")
        QMessageBox.information(self, "Export 完成", f"已保存到\n{out_path}")

    def _on_error(self, msg: str):
        self.lbl_status.setText(f"Status: ❌ {msg}")
        QMessageBox.warning(self, "Export 失败", msg)

    def _cleanup(self, *args):
        self.btn_export.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self._thread = None
        self._worker = None
