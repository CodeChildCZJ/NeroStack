"""Dataset 模块容器:2 子 tab (Browser, Stats)."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTabWidget
from nero_data_ui.app.i18n import tr
from nero_data_ui.modules.dataset.browser import DatasetBrowserTab
from nero_data_ui.modules.dataset.stats import StatsTab


class DatasetModule(QWidget):
    def __init__(self, recorder=None):
        """recorder: RecorderController(可选)。

        P0-2: 传入后,Browser 删 ep 时若打开的 dataset 与 recorder 当前
        dataset_dir 一致,会通知 recorder 强制重建 LeRobotDataset(它内存里
        的 meta 已被 delete_episode 弄脏,下一次 SAVE 的 next_idx 会错位)。
        旧调用方不传 recorder 仍可工作,只是失去这层保护。
        """
        super().__init__()
        self.tabs = QTabWidget()
        self.browser = DatasetBrowserTab(recorder=recorder)
        self.stats = StatsTab()
        self.tabs.addTab(self.browser, tr("tab.browser", "Browser"))
        self.tabs.addTab(self.stats, tr("tab.stats", "Stats"))

        # Browser → Stats:切 dataset 时同步
        self._orig_browser_open = self.browser._on_open
        # 在 browser.refresh 之后同步当前 dataset_dir 到 stats
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # Stats → Browser:点 issue 跳到 Browser tab 并选中 ep
        self.stats.jump_to_episode.connect(self._jump_to_episode)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)

    def _on_tab_changed(self, idx: int):
        # 切到 Stats 时,如果 Browser 已选 dataset 就同步过去
        if self.tabs.widget(idx) is self.stats:
            self.stats.set_dataset_dir(self.browser.dataset_dir)

    def _jump_to_episode(self, ep_idx: int):
        # 切到 Browser tab + 选中对应 ep
        self.tabs.setCurrentWidget(self.browser)
        for row in range(self.browser.list_widget.count()):
            item = self.browser.list_widget.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == ep_idx:
                self.browser.list_widget.setCurrentRow(row)
                break

    def on_enter(self):
        # 进数据集模块时默认同步当前 AppState.dataset_dir，立刻能看刚采完的目录
        try:
            from nero_data_ui.app.state import get_app_state
            ds = get_app_state().dataset_dir
            if ds is not None and self.browser.dataset_dir is None:
                self.browser.dataset_dir = ds
            elif ds is not None and ds != getattr(self, "_last_synced_ds", None):
                self.browser.dataset_dir = ds
            self._last_synced_ds = ds
        except Exception as e:
            print(f"[DatasetModule on_enter default ds] {e!r}")
        if self.browser.dataset_dir is not None:
            self.browser._refresh_async(rescan=not self.browser._combo_populated)
            if self.tabs.currentWidget() is self.stats:
                self.stats.set_dataset_dir(self.browser.dataset_dir)

    def on_leave(self):
        # 停 replay 播放(释放资源)
        self.browser.replay.stop()
