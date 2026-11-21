"""全局 AppState 单例,跨模块状态 + 持久化."""
import json
import os
from pathlib import Path
from typing import Optional
from PyQt6.QtCore import QObject, pyqtSignal


def _default_config_path() -> Path:
    # 优先级 1: 环境变量 NERO_CONFIG(给开发者 override)
    env = os.environ.get("NERO_CONFIG")
    if env:
        return Path(env)
    # 优先级 2: 用户家目录 ~/.nero_data_ui/config.json (跨 frozen / src 共享,
    # 避免 frozen exe 写到 _internal/ 下每次 rebuild 被覆盖)
    return Path.home() / ".nero_data_ui" / "config.json"


DEFAULT_CONFIG_PATH = _default_config_path()


class AppState(QObject):
    # 信号
    # B7: dataset 允许被清空 → 信号需要能传 None,改成 object 避免 pyqtSignal(Path)
    # 在传 None 时被 PyQt 拦掉
    dataset_changed = pyqtSignal(object)
    task_changed = pyqtSignal(str)
    hardware_connected = pyqtSignal(bool)
    cam_mapping_changed = pyqtSignal(dict)
    config_changed = pyqtSignal(dict)

    def __init__(self, config_path: Optional[Path] = None):
        super().__init__()
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        # 默认值
        self.dataset_dir: Optional[Path] = None
        self.task: str = ""
        self.cam_mapping: dict = {}
        # B5: 这俩之前是 settings.py 写成 AppState 动态 attr,save 没 dump → 重启就丢
        self.cam_mapping_file: Optional[str] = None
        self.show_details_default: bool = False
        self.fps_default: int = 30
        self.can_channel: str = "0"
        self.recording_warn_low_fps: bool = True
        self.auto_discard_short: bool = False
        self.theme: str = "dark"
        self.language: str = "zh"
        # B5: 进度反馈目标值。Settings 可改;持久化到 config.json。
        # target_episodes:本批要采的 episode 总数(默认 30)
        # target_episode_seconds:每条 episode 期望时长(秒,默认 15);
        #   LiveView header/ProgressBar 用 fps * 秒数 转成 frame 目标。
        self.target_episodes: int = 30
        self.target_episode_seconds: int = 15
        # 关 UI 时是否自动 Finalize stats.json(默认 True - 推荐)
        # True:closeEvent 跳过 QMessageBox.question,直接走 finalize(进度对话框可见)
        # False:走原来弹窗问"现在生成?"的路径
        # 2026-11-10 czj 定默认关: 开着时每次关 UI 都重写所选 dataset 的 stats.json (哪怕本次没录)。
        # 关 = 只有本次会话存过 episode 才弹窗问; 没录过不碰。
        self.auto_finalize_on_close: bool = False
        # 2026-11-10 czj 定: software_teleop 采集用单独的数据集目录 (不和旧固件联动采的 dataset 混写)。
        # 持久化为 config "dataset_dir_software_teleop"; 激活后 dataset_dir = 它, 旧值留在 _legacy_dataset_dir 原样写回
        self.dataset_dir_software_teleop: Optional[Path] = None
        self._legacy_dataset_dir: Optional[Path] = None
        self._software_dataset_active: bool = False
        # Plan3 T8: 硬件后端 "legacy" / "realstack"; None = 未设置 (走 backend_select 默认)。重启 UI 生效
        self.hardware_backend: Optional[str] = None
        # 2026-11-10: realstack 后端的采集模式 "software_teleop" (默认: 主臂单独 USB-CAN, PC 经安全链转发, 从臂使能)
        # / "firmware_linkage" (旧接线: 主从共总线固件联动, 只读); collect_profile = software_teleop 用的 realstack
        # profile (collect_software_fast / collect_software)。legacy 后端不看这两项。重启 UI 生效
        self.collect_mode: str = "software_teleop"
        self.collect_profile: str = "collect_software_fast"
        self._hardware_connected: bool = False

    def set_task(self, task: str):
        self.task = task
        self.task_changed.emit(task)

    def set_dataset(self, path: Optional[Path], notify: bool = True):
        """notify=False: 静默更新内部字段(用于 RecorderController fallback 同步,
        否则会触发 dataset_changed → recorder.set_dataset → 把刚建好的 _recorder 清掉)。

        B7: path 允许 None(Settings 里清空 dataset_dir 框 → Apply)。
        """
        self.dataset_dir = Path(path) if path is not None else None
        if notify:
            self.dataset_changed.emit(self.dataset_dir)

    def activate_software_teleop_dataset(self, default: Optional[Path]) -> Optional[Path]:
        """software_teleop 模式启动时调: dataset_dir 换成软件遥操专用目录 (没设过 → default), 旧目录保留不动。"""
        if not self._software_dataset_active:
            self._legacy_dataset_dir = self.dataset_dir
            self._software_dataset_active = True
        self.dataset_dir = self.dataset_dir_software_teleop or (Path(default) if default else None)
        return self.dataset_dir

    def set_cam_mapping(self, mapping: dict):
        self.cam_mapping = dict(mapping)
        self.cam_mapping_changed.emit(self.cam_mapping)

    def set_hardware_connected(self, on: bool):
        self._hardware_connected = on
        self.hardware_connected.emit(on)

    def save(self):
        if self._software_dataset_active:   # 当前目录是软件遥操专用的 → 写到它自己的键, 旧键原样
            self.dataset_dir_software_teleop = self.dataset_dir
            legacy = self._legacy_dataset_dir
        else:
            legacy = self.dataset_dir
        sw = self.dataset_dir_software_teleop
        data = {
            "dataset_dir": str(legacy) if legacy else None,
            "dataset_dir_software_teleop": str(sw) if sw else None,
            "task": self.task,
            "cam_mapping": self.cam_mapping,
            "cam_mapping_file": self.cam_mapping_file,
            "fps_default": self.fps_default,
            "can_channel": self.can_channel,
            "recording_warn_low_fps": self.recording_warn_low_fps,
            "auto_discard_short": self.auto_discard_short,
            "theme": self.theme,
            "language": self.language,
            "show_details_default": self.show_details_default,
            "target_episodes": self.target_episodes,
            "target_episode_seconds": self.target_episode_seconds,
            "auto_finalize_on_close": self.auto_finalize_on_close,
            "collect_mode": self.collect_mode,
            "collect_profile": self.collect_profile,
        }
        if self.hardware_backend:   # Plan3 T8: 只在设置过时写, 旧 config.json 内容不变
            data["hardware_backend"] = self.hardware_backend
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self):
        if not self.config_path.exists():
            return
        # utf-8-sig 兼容 Windows PowerShell `Set-Content -Encoding UTF8`
        # / Notepad 等编辑器另存为 UTF-8 时写入的 BOM(0xEF 0xBB 0xBF)
        with open(self.config_path, encoding="utf-8-sig") as f:
            d = json.load(f)
        dd = d.get("dataset_dir")
        self.dataset_dir = Path(dd) if dd else None
        ds = d.get("dataset_dir_software_teleop")
        self.dataset_dir_software_teleop = Path(ds) if ds else None
        self.task = d.get("task", "")
        self.cam_mapping = d.get("cam_mapping", {})
        self.cam_mapping_file = d.get("cam_mapping_file")  # 可能为 None
        self.fps_default = d.get("fps_default", 30)
        self.can_channel = d.get("can_channel", "0")
        self.recording_warn_low_fps = d.get("recording_warn_low_fps", True)
        self.auto_discard_short = d.get("auto_discard_short", False)
        self.theme = d.get("theme", "dark")
        self.language = d.get("language", "zh")
        self.show_details_default = d.get("show_details_default", False)
        # B5: 容错读取(老 config.json 没这俩字段 → 用默认)
        self.target_episodes = int(d.get("target_episodes", 30))
        self.target_episode_seconds = int(d.get("target_episode_seconds", 15))
        self.auto_finalize_on_close = bool(d.get("auto_finalize_on_close", False))
        self.hardware_backend = d.get("hardware_backend")   # Plan3 T8
        self.collect_mode = d.get("collect_mode") or "software_teleop"
        self.collect_profile = d.get("collect_profile") or "collect_software_fast"
        self.config_changed.emit(d)


# 全局单例
_global_state: Optional[AppState] = None


def get_app_state() -> AppState:
    global _global_state
    if _global_state is None:
        _global_state = AppState()
        _global_state.load()
    return _global_state
