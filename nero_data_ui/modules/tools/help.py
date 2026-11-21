"""Help tab — 内嵌中文用户手册.

QTextBrowser 自带 markdown 渲染(Qt 5.14+),不引入额外依赖.
本地链接 / 锚点都能用;setOpenExternalLinks(True) 让 http(s) 链接走系统浏览器.

设计:
* 只读 markdown 文件 nero_data_ui/modules/tools/user_manual_zh.md
* 没有动态状态 — 不订阅任何信号,on_enter/on_leave 也不需要
* 文件缺失时显示 fallback 提示,不抛异常 — 容错好
"""
from pathlib import Path

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTextBrowser


_MANUAL_FILE = Path(__file__).parent / "user_manual_zh.md"


class HelpTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        # 字号略大一点,长文档读起来舒服
        self.browser.setStyleSheet(
            "QTextBrowser { font-size: 13px; line-height: 1.5; padding: 8px; }"
        )

        # 加载 markdown(QTextBrowser.setMarkdown 在 Qt 5.14+ / PyQt6 都支持)
        self._reload()

        layout.addWidget(self.browser)

    def _reload(self):
        if _MANUAL_FILE.exists():
            try:
                md = _MANUAL_FILE.read_text(encoding="utf-8")
                self.browser.setMarkdown(md)
                return
            except Exception as e:
                self.browser.setPlainText(
                    f"加载用户手册失败:{e!r}\n\n"
                    f"文件路径:{_MANUAL_FILE}"
                )
                return
        self.browser.setPlainText(
            "用户手册文件丢失。\n\n"
            f"应存在于:{_MANUAL_FILE}\n\n"
            "请从 git 仓库恢复,或重新拉取代码。"
        )

    # 标准生命周期 hooks(ToolsModule 切换 tab 会调,允许不实现)
    def on_enter(self):
        # 每次进 tab 重新读一次 — 用户编辑了 markdown 不用重启 UI 就能看到
        self._reload()

    def on_leave(self):
        pass
