# nero_data_ui/widgets/collapsible.py
"""Theme-aware collapsible section with non-focus-stealing header button."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QToolButton, QFrame, QSizePolicy


class CollapsibleSection(QWidget):
    def __init__(self, title: str, expanded: bool = False):
        super().__init__()
        self.toggle = QToolButton(text=f"  {title}")
        self.toggle.setObjectName("collapsibleToggle")
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.content = QFrame()
        self.content.setObjectName("collapsibleContent")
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
