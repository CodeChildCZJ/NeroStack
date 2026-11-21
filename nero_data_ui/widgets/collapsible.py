# nero_data_ui/widgets/collapsible.py
"""可折叠面板:▼/▶ 标题 + 内容."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QToolButton, QFrame


class CollapsibleSection(QWidget):
    def __init__(self, title: str, expanded: bool = False):
        super().__init__()
        self.toggle = QToolButton(text=f"  {title}")
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        # 加大、加深、加边框,在深色主题下清晰可见
        self.toggle.setStyleSheet(
            "QToolButton {"
            "  background-color: #2d2d30;"
            "  color: #d4d4d4;"
            "  border: 1px solid #444;"
            "  padding: 6px 10px;"
            "  text-align: left;"
            "  font-weight: bold;"
            "  font-size: 13px;"
            "}"
            "QToolButton:hover { background-color: #094771; }"
            "QToolButton:checked { background-color: #094771; color: white; }"
        )

        self.content = QFrame()
        self.content.setVisible(expanded)
        self._update_arrow(expanded)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toggle)
        layout.addWidget(self.content)

        self.toggle.toggled.connect(self._on_toggled)

    def set_content_layout(self, layout):
        self.content.setLayout(layout)

    def _on_toggled(self, on: bool):
        self.content.setVisible(on)
        self._update_arrow(on)

    def _update_arrow(self, expanded: bool):
        self.toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
