"""NERO Data UI 入口.

用法:
  python -m nero_data_ui
  或 python nero_data_ui/main.py
"""
import sys
import os
import traceback
from pathlib import Path

# 让 sibling import data_pipeline 工作
sys.path.insert(0, str(Path(__file__).parent.parent))


# PyInstaller --windowed (console=False) 模式下 sys.stdout / sys.stderr = None。
# huggingface datasets 在 embed_images() 调 dataset.map() 时启 tqdm 进度条
# (hf_tqdm),tqdm 在 std.py:1495 / utils.py:140 调 fp.write() 时撞 AttributeError
# 'NoneType has no write' — 整条 save_episode() 链路爆,UI 看到 AttributeError。
# 必须在 *任何* import datasets/tqdm 之前修。两手:
#   1) 给 None 的 stderr/stdout 套 NullWriter,任何后续 write/flush/isatty 不挂
#   2) HF_DATASETS_DISABLE_PROGRESS_BARS=1 + TQDM_DISABLE=1 双保险关进度条
if getattr(sys, "frozen", False):
    class _NullWriter:
        def write(self, *a, **kw): return 0
        def flush(self, *a, **kw): pass
        def isatty(self): return False
        def fileno(self): raise OSError("frozen NullWriter has no fileno")
        def close(self): pass
        def writable(self): return True
        encoding = "utf-8"
        errors = "ignore"
        closed = False
    if sys.stdout is None:
        sys.stdout = _NullWriter()
    if sys.stderr is None:
        sys.stderr = _NullWriter()
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")

# 2026-11-10 上机实测: 打开已有 dataset 时 `datasets.load_dataset` 先发一个下载计数 HEAD 请求
# (head_hf_s3, 走系统代理) 占 2.65 s / 共 4.2 s; 软件遥操时这段在 GUI 线程跑, 抢 GIL 让主臂读数陈旧
# 177 ms → 控制环 teleop_lost。数据集全是本地 'local/xxx', 不需要 hub → 必须在 import datasets 之前关网。
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def _install_crash_logger():
    """PyInstaller --windowed 模式吞掉 stderr,出错只显示 "Unhandled exception in script"。
    装一个 sys.excepthook 把 traceback 写到 exe 同目录的 crash.log,
    用户/开发者能看到真正的错误。
    """
    if getattr(sys, "frozen", False):
        log_dir = Path(sys.executable).parent
    else:
        log_dir = Path(__file__).parent
    log_path = log_dir / "crash.log"

    def _hook(exc_type, exc_val, tb):
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write("=== unhandled exception ===\n")
                traceback.print_exception(exc_type, exc_val, tb, file=f)
                f.write("\n")
        except Exception:
            pass
        # 也走默认 hook(在 console 模式仍可看到)
        sys.__excepthook__(exc_type, exc_val, tb)

    sys.excepthook = _hook


_install_crash_logger()


def _ensure_qt_dll_path():
    """PyInstaller --windowed bundle 里 Qt6Core.dll 在 _internal/PyQt6/Qt6/bin/,
    但 Windows DLL loader 默认搜不到那里,QtCore.pyd import 会报
    'ImportError: DLL load failed while importing QtCore: 找不到指定的程序'.

    主动加 PATH + add_dll_directory + 预加载关键 DLL,确保 Qt6Core 拿到正确版本。
    在 frozen 模式才生效,源码运行时是 noop。
    """
    if not getattr(sys, "frozen", False):
        return
    import ctypes
    from ctypes import wintypes
    base = Path(sys.executable).parent / "_internal"
    if not base.exists():
        # 防御:某些 PyInstaller 版本不分 _internal,直接放 exe 同级
        base = Path(sys.executable).parent
    qt_bin = base / "PyQt6" / "Qt6" / "bin"

    for d in [str(base), str(qt_bin)]:
        if hasattr(os, "add_dll_directory") and os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

    # PyInstaller 在 frozen 模式 hook 了 ctypes.WinDLL — 它会先查 sys._MEIPASS 表,
    # PyQt6/Qt6/bin/ 不在表里就报 "Most likely this dynlib/dll was not found".
    # 用 kernel32.LoadLibraryExW 直接绕过,把 14.44.35211 版本提前固化在内存。
    if qt_bin.is_dir():
        LoadLibraryEx = ctypes.windll.kernel32.LoadLibraryExW
        LoadLibraryEx.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
        LoadLibraryEx.restype = wintypes.HMODULE
        LOAD_WITH_ALTERED_SEARCH_PATH = 0x00000008
        log_lines = []
        for dll in ["VCRUNTIME140.dll", "VCRUNTIME140_1.dll", "vcruntime140_threads.dll",
                    "MSVCP140.dll", "MSVCP140_1.dll", "MSVCP140_2.dll",
                    "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll",
                    "concrt140.dll", "vccorlib140.dll",
                    "icuuc.dll", "icudt73.dll",   # ICU 是 Qt6Core 必须的
                    "Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll"]:
            p = qt_bin / dll if (qt_bin / dll).exists() else base / dll
            if not p.is_file():
                log_lines.append(f"{dll}: not in bundle")
                continue
            h = LoadLibraryEx(str(p), 0, LOAD_WITH_ALTERED_SEARCH_PATH)
            if not h:
                err = ctypes.get_last_error() or 0
                try:
                    msg = ctypes.FormatError(err)
                except Exception:
                    msg = "<unknown>"
                log_lines.append(f"{dll}: LoadLibraryEx failed err={err} ({hex(err)}) {msg!r}")
            else:
                log_lines.append(f"{dll}: OK h={hex(int(h))}")
        # 一次性写日志
        try:
            with open(Path(sys.executable).parent / "qt_preload.log", "w", encoding="utf-8") as f:
                f.write("\n".join(log_lines) + "\n")
        except Exception:
            pass


_ensure_qt_dll_path()


def _patch_lerobot_offline():
    """LeRobotDataset resume 时调 get_safe_version → list_repo_refs → hub 401.
    我们的 repo_id 都是本地 'local/xxx',hub 上没有。
    monkey-patch 让它本地工作:跳过 hub 验证,直接返回 info.json 里的 codebase_version.
    """
    try:
        from lerobot.common.datasets import utils as _ds_utils
        _orig_get_safe_version = _ds_utils.get_safe_version

        def _patched_get_safe_version(repo_id, version):
            # 本地 repo_id 'local/...' 直接返回 version 字符串,不查 hub
            if isinstance(repo_id, str) and repo_id.startswith("local/"):
                return str(version)
            return _orig_get_safe_version(repo_id, version)

        _ds_utils.get_safe_version = _patched_get_safe_version
        # 也要 patch 模块里已被 from import 的引用
        from lerobot.common.datasets import lerobot_dataset as _ld
        if hasattr(_ld, "get_safe_version"):
            _ld.get_safe_version = _patched_get_safe_version
    except Exception as e:
        print(f"[patch_lerobot_offline] {e!r}")


_patch_lerobot_offline()

from PyQt6.QtCore import QDir, QLockFile, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication, QMessageBox, QSplashScreen
from nero_data_ui.app.main_window import MainWindow


def _make_splash_pixmap() -> QPixmap:
    """画一个不依赖外部图片的 splash 背景 — 双击 exe 后用户立刻看到的窗口。
    深色背景 + 标题 + "正在加载..." 提示,防止用户以为没反应又点一次。
    """
    pix = QPixmap(500, 280)
    pix.fill(QColor("#1e1e1e"))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    # 标题
    painter.setPen(QColor("#4ec9b0"))
    painter.setFont(QFont("Microsoft YaHei", 24, QFont.Weight.Bold))
    painter.drawText(
        pix.rect().adjusted(0, 60, 0, 0),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        "NERO 数据采集器",
    )
    # 副标题
    painter.setPen(QColor("#888"))
    painter.setFont(QFont("Microsoft YaHei", 11))
    painter.drawText(
        pix.rect().adjusted(0, 130, 0, 0),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        "正在加载...",
    )
    painter.drawText(
        pix.rect().adjusted(0, 160, 0, 0),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        "Loading PyQt6 + LeRobot + camera/CAN drivers",
    )
    painter.drawText(
        pix.rect().adjusted(0, 200, 0, 0),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
        "首次启动需 5-10 秒,请稍候",
    )
    painter.end()
    return pix


def main():
    # C4: 单实例锁 — 双击桌面图标启动第二个实例时,会抢摄像头让第一个变黑屏。
    # QLockFile 是文件 + PID 机制,正常退出时 QLockFile 析构自动 unlock;进程崩了
    # 留下 stale lock,setStaleLockTime(0) 让 Qt 通过 PID 探测自动判 stale。
    # lock 必须在 app 生命周期内一直存活,所以挂到全局名字下(不让 GC)。
    # 注意:QApplication 必须先于 QMessageBox 创建,否则弹窗会段错误。
    app = QApplication(sys.argv)
    app.setApplicationName("NERO Data Collector")

    # 立刻显示 splash,让用户知道在加载(防重复双击 exe 启动多份)。
    # WindowStaysOnTopHint 让 splash 不被其它窗口压住;processEvents 触发实际绘制。
    splash = QSplashScreen(_make_splash_pixmap(), Qt.WindowType.WindowStaysOnTopHint)
    splash.show()
    app.processEvents()

    splash.showMessage(
        "检查实例 lock...",
        Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
        QColor("#888"),
    )
    app.processEvents()

    global _instance_lock
    _instance_lock = QLockFile(QDir.tempPath() + "/nero_data_ui.lock")
    _instance_lock.setStaleLockTime(0)
    if not _instance_lock.tryLock(100):
        # 强制清 stale lock 再试一次 — Qt PID 探测在 frozen exe 下不稳,
        # 上次进程被强杀(任务管理器 / Stop-Process)QLockFile 不析构,
        # PID 复用时也认不出 stale → removeStaleLockFile + retry
        if _instance_lock.removeStaleLockFile():
            print("[main] removed stale lock, retrying tryLock")
            if not _instance_lock.tryLock(100):
                splash.close()
                QMessageBox.warning(
                    None,
                    "NERO 已在运行",
                    "NERO 数据采集器已经在运行,请到任务栏找到原窗口。\n\n"
                    "如果你确定没有其它窗口,可能是上次未正常退出。\n"
                    "请打开任务管理器结束所有 nero_data_collector / python 进程后重启。",
                )
                sys.exit(1)
        else:
            splash.close()
            QMessageBox.warning(
                None,
                "NERO 已在运行",
                "NERO 数据采集器已经在运行,请到任务栏找到原窗口。\n\n"
                "如果你确定没有其它窗口,可能是上次未正常退出。\n"
                "请打开任务管理器结束所有 nero_data_collector / python 进程后重启。",
            )
            sys.exit(1)

    splash.showMessage(
        "初始化主界面...",
        Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
        QColor("#888"),
    )
    app.processEvents()

    # UI 启动后 500ms 后台 try auto-connect 一次,失败静默(状态显示"已断开"),
    # 用户可手动按左下角"🔌 连接"按钮重试。SDK 崩了(USB-CAN heap corruption / cam 抢资源)
    # 也只影响连接动作,UI 主进程不受影响。连接前 _hw_action 会先跑 can_probe 子进程探测。
    win = MainWindow()
    splash.finish(win)  # splash 在 MainWindow show 时自动消失
    win.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
