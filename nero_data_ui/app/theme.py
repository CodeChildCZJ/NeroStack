# nero_data_ui/app/theme.py
"""Modern Dark/Light QSS theme + semantic color tokens."""

DARK_COLORS = {
    # Surfaces & typography
    "bg":         "#0f1217",
    "surface":    "#161b22",
    "elevated":   "#21262d",
    "border":     "#2d333b",
    "text":       "#e6edf3",
    "muted":      "#8b949e",

    # Semantic
    "ok":         "#3fb950",
    "rec":        "#f85149",
    "warn":       "#d29922",
    "info":       "#2f81f7",
    "saving":     "#388bfd",
    "save_failed_bg": "#d29922",

    # Recording button pairs
    "btn_rec_bg":       "#da3633",
    "btn_rec_fg":       "#ffffff",
    "btn_idle_bg":      "#238636",
    "btn_idle_fg":      "#ffffff",
    "btn_paused_bg":    "#9e6a03",
    "btn_paused_fg":    "#ffffff",
    "btn_saving_bg":    "#1f6feb",
    "btn_saving_fg":    "#ffffff",
    "btn_failed_bg":    "#9e6a03",
    "btn_failed_fg":    "#ffffff",
    "btn_save_bg":      "#1f6feb",
    "btn_save_fg":      "#ffffff",
    "btn_discard_bg":   "#21262d",
    "btn_discard_fg":   "#f85149",
    "btn_discard_border": "#6e292d",

    # Telemetry mono text
    "mono_cyan":   "#79c0ff",
    "mono_green":  "#7ee787",
    "mono_yellow": "#e3b341",
    "mono_red":    "#ff7b72",

    # Camera frame
    "cam_idle_border": "#2d333b",
    "cam_rec_border":  "#da3633",
    "cam_bg":          "#090b0e",

    # Toast
    "toast_bg":     "#da3633",
    "toast_fg":     "#ffffff",
    "toast_ok_bg":  "#238636",
    "toast_ok_fg":  "#ffffff",
    "toast_warn_bg": "#9e6a03",
    "toast_warn_fg": "#ffffff",

    # Plot
    "plot_bg":   "#161b22",
    "plot_axis": "#8b949e",
    "plot_bar":  "#2f81f7",
}

LIGHT_COLORS = {
    "bg":         "#f4f6f9",
    "surface":    "#ffffff",
    "elevated":   "#f0f3f7",
    "border":     "#d8dee4",
    "text":       "#1f2328",
    "muted":      "#656d76",

    "ok":         "#1a7f37",
    "rec":        "#cf222e",
    "warn":       "#9a6700",
    "info":       "#0969da",
    "saving":     "#0969da",
    "save_failed_bg": "#bf8700",

    "btn_rec_bg":       "#cf222e",
    "btn_rec_fg":       "#ffffff",
    "btn_idle_bg":      "#1f883d",
    "btn_idle_fg":      "#ffffff",
    "btn_paused_bg":    "#bf8700",
    "btn_paused_fg":    "#ffffff",
    "btn_saving_bg":    "#0969da",
    "btn_saving_fg":    "#ffffff",
    "btn_failed_bg":    "#bf8700",
    "btn_failed_fg":    "#ffffff",
    "btn_save_bg":      "#0969da",
    "btn_save_fg":      "#ffffff",
    "btn_discard_bg":   "#ffffff",
    "btn_discard_fg":   "#cf222e",
    "btn_discard_border": "#cf222e",

    "mono_cyan":   "#0550ae",
    "mono_green":  "#116329",
    "mono_yellow": "#7d4e00",
    "mono_red":    "#cf222e",

    "cam_idle_border": "#d0d7de",
    "cam_rec_border":  "#cf222e",
    "cam_bg":          "#161b22",

    "toast_bg":     "#cf222e",
    "toast_fg":     "#ffffff",
    "toast_ok_bg":  "#1f883d",
    "toast_ok_fg":  "#ffffff",
    "toast_warn_bg": "#bf8700",
    "toast_warn_fg": "#ffffff",

    "plot_bg":   "#ffffff",
    "plot_axis": "#656d76",
    "plot_bar":  "#0969da",
}

# Mutated in-place by apply_theme() so existing imports of COLORS stay synced.
COLORS = dict(DARK_COLORS)
_CURRENT_THEME = "dark"


def current_theme() -> str:
    return _CURRENT_THEME


def _build_qss(c: dict, is_light: bool) -> str:
    hover_bg = "#e6ebf1" if is_light else "#2b313a"
    sel_bg = "#ddf4ff" if is_light else "#1b2d45"
    sel_fg = "#0969da" if is_light else "#79c0ff"
    sel_border = "#54aeff" if is_light else "#2f81f7"
    dis_bg = "#eaeef2" if is_light else "#161b22"
    dis_fg = "#8c959f" if is_light else "#484f58"
    input_bg = "#ffffff" if is_light else "#0d1117"
    tab_hover = "#eef2f6" if is_light else "#1f242c"
    return f"""
QWidget {{
    font-family: "Segoe UI", "Microsoft YaHei UI", "PingFang SC", sans-serif;
    font-size: 13px;
    color: {c['text']};
}}
QMainWindow, QDialog {{
    background-color: {c['bg']};
}}
QWidget#sidebarContainer {{
    background-color: {c['surface']};
    border-right: 1px solid {c['border']};
}}
QFrame#sidebarCard, QFrame#sessionCard, QFrame#statusCard {{
    background-color: {c['elevated']};
    border: 1px solid {c['border']};
    border-radius: 8px;
}}
QFrame#teleopCard {{
    background-color: {c['elevated']};
    border: 1px solid {c['border']};
    border-radius: 8px;
}}
QLabel {{
    color: {c['text']};
    background: transparent;
}}
QLabel#brandTitle {{
    font-size: 15px;
    font-weight: 700;
    color: {c['text']};
}}
QLabel#brandSub {{
    font-size: 11px;
    color: {c['muted']};
}}
QLabel#mutedText {{
    font-size: 11px;
    color: {c['muted']};
}}
QLabel#pillBadge {{
    background-color: {c['surface']};
    border: 1px solid {c['border']};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    color: {c['muted']};
}}
QListWidget {{
    background-color: transparent;
    color: {c['text']};
    border: none;
    outline: none;
    padding: 4px 0;
}}
QListWidget#sidebarNav::item {{
    padding: 9px 12px;
    margin: 2px 0;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
}}
QListWidget#sidebarNav::item:hover {{
    background-color: {hover_bg};
}}
QListWidget#sidebarNav::item:selected {{
    background-color: {sel_bg};
    color: {sel_fg};
    font-weight: 600;
}}
QListWidget#episodeList {{
    background-color: {c['surface']};
    border: 1px solid {c['border']};
    border-radius: 8px;
    padding: 4px;
}}
QListWidget#episodeList::item {{
    padding: 7px 10px;
    border-radius: 5px;
    margin: 1px 0;
}}
QListWidget#episodeList::item:hover {{
    background-color: {hover_bg};
}}
QListWidget#episodeList::item:selected {{
    background-color: {sel_bg};
    color: {sel_fg};
}}
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {c['border']};
    background: transparent;
    margin-top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {c['muted']};
    padding: 8px 16px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}}
QTabBar::tab:hover {{
    color: {c['text']};
    background: {tab_hover};
}}
QTabBar::tab:selected {{
    color: {c['text']};
    border-bottom: 2px solid {sel_border};
    font-weight: 600;
}}
QStatusBar {{
    background-color: {c['surface']};
    color: {c['muted']};
    border-top: 1px solid {c['border']};
    font-size: 12px;
    min-height: 26px;
}}
QStatusBar::item {{
    border: none;
}}
QPushButton {{
    background-color: {c['elevated']};
    color: {c['text']};
    border: 1px solid {c['border']};
    padding: 6px 12px;
    border-radius: 6px;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {hover_bg};
    border-color: {sel_border};
}}
QPushButton:pressed {{
    background-color: {sel_bg};
}}
QPushButton:disabled {{
    background-color: {dis_bg};
    color: {dis_fg};
    border-color: {c['border']};
}}
QPushButton#primaryBtn {{
    background-color: {c['info']};
    color: #ffffff;
    border: 1px solid {c['info']};
    font-weight: 600;
}}
QPushButton#primaryBtn:hover {{
    background-color: #388bfd;
    border-color: #58a6ff;
}}
QPushButton#primaryBtn:disabled {{
    background-color: {dis_bg};
    color: {dis_fg};
    border-color: {c['border']};
}}
QPushButton#dangerBtn {{
    background-color: {c['btn_rec_bg']};
    color: #ffffff;
    border: 1px solid {c['btn_rec_bg']};
    font-weight: 700;
}}
QPushButton#dangerBtn:hover {{
    background-color: #e5534b;
}}
QPushButton#dangerBtn:disabled {{
    background-color: {dis_bg};
    color: {dis_fg};
    border-color: {c['border']};
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background-color: {input_bg};
    color: {c['text']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: {c['info']};
    selection-color: #ffffff;
}}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border-color: {sel_border};
}}
QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{
    background-color: {dis_bg};
    color: {dis_fg};
}}
QComboBox::drop-down {{
    border: none;
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background-color: {c['surface']};
    color: {c['text']};
    border: 1px solid {c['border']};
    selection-background-color: {sel_bg};
    selection-color: {sel_fg};
}}
QGroupBox {{
    background-color: {c['surface']};
    border: 1px solid {c['border']};
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: {c['muted']};
}}
QToolButton#collapsibleToggle {{
    background-color: {c['surface']};
    color: {c['text']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 7px 10px;
    text-align: left;
    font-weight: 600;
    font-size: 13px;
}}
QToolButton#collapsibleToggle:hover {{
    background-color: {hover_bg};
}}
QToolButton#collapsibleToggle:checked {{
    border-bottom-left-radius: 0;
    border-bottom-right-radius: 0;
}}
QFrame#collapsibleContent {{
    background-color: {c['surface']};
    border: 1px solid {c['border']};
    border-top: none;
    border-bottom-left-radius: 6px;
    border-bottom-right-radius: 6px;
}}
QProgressBar {{
    background-color: {c['elevated']};
    border: none;
    border-radius: 3px;
}}
QProgressBar::chunk {{
    background-color: {c['ok']};
    border-radius: 3px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {c['border']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    height: 14px;
    margin: -5px 0;
    background: {c['info']};
    border-radius: 7px;
}}
QSplitter::handle {{
    background-color: {c['border']};
    width: 1px;
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QCheckBox {{
    spacing: 8px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {c['border']};
    background-color: {input_bg};
}}
QCheckBox::indicator:hover {{
    border-color: {sel_border};
}}
QCheckBox::indicator:checked {{
    background-color: {c['info']};
    border-color: {c['info']};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {c['border']};
    border-radius: 4px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
"""


DARK_QSS = _build_qss(DARK_COLORS, is_light=False)
LIGHT_QSS = _build_qss(LIGHT_COLORS, is_light=True)


def apply_theme(app, theme: str = "dark"):
    """Apply dark/light theme and sync COLORS tokens in-place."""
    global _CURRENT_THEME
    is_light = (theme == "light")
    _CURRENT_THEME = "light" if is_light else "dark"
    COLORS.clear()
    COLORS.update(LIGHT_COLORS if is_light else DARK_COLORS)
    qss = LIGHT_QSS if is_light else DARK_QSS
    if app is None:
        return
    app.setStyleSheet("")
    app.setStyleSheet(qss)
    try:
        for w in app.allWidgets():
            st = w.style()
            if st is not None:
                st.unpolish(w)
                st.polish(w)
            w.update()
    except Exception as e:
        print(f"[apply_theme repolish warn] {e!r}")
