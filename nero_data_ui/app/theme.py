# nero_data_ui/app/theme.py
"""QSS 主题 + 颜色 token."""

# B6: 颜色 token 收敛。Python 代码里 setStyleSheet / RichText 中的 hex 颜色一律
# 从这里取,避免散落各文件改 theme 时找瞎眼。QSS 字符串里嵌的颜色暂不动
# (只在 apply_theme 调用时整片替换,成本低)。
#
# 命名按"语义"而非"色相",将来出 LIGHT 主题再加 COLORS_LIGHT,apply_theme 切换。
#
# 配色参考 GitHub Primer + VSCode dark — ok=GitHub green,bad=GitHub red,
# mono_* 取 VSCode 默认 token 色,跟编辑器一致。
COLORS = {
    # 语义色
    "ok":      "#2da44e",   # connected / green light
    "rec":     "#cf222e",   # RECORDING / error red
    "warn":    "#dcdcaa",   # PAUSED / 黄
    "info":    "#0969da",   # SAVING / link blue (用于 SAVE 按钮等中性蓝)
    "saving":  "#569cd6",   # 保留旧 header SAVING 徽章蓝(略浅,夜间更柔)
    "save_failed_bg": "#d77a02",   # 橙底 — SAVE_FAILED 提示用户重试
    "muted":   "#888",      # 未连接 / 灰

    # 录制按钮专用(前景+背景配对)
    "btn_rec_bg":  "#cf222e",   # RECORDING 红底
    "btn_rec_fg":  "#ffffff",
    "btn_idle_bg": "#2da44e",   # IDLE 绿底
    "btn_idle_fg": "#ffffff",
    "btn_paused_bg": "#dcdcaa", # PAUSED 黄底
    "btn_paused_fg": "#000000",
    "btn_saving_bg": "#0969da", # SAVING 蓝底
    "btn_saving_fg": "#ffffff",
    "btn_failed_bg": "#d77a02", # SAVE_FAILED 橙底
    "btn_failed_fg": "#000000",
    "btn_save_bg": "#0969da",   # btn_save 常态蓝底
    "btn_save_fg": "#ffffff",
    "btn_discard_border": "#a40e26",  # btn_discard 危险动作:暗红边框

    # 数值面板 mono 文本色(LiveView details)
    "mono_cyan":  "#4ec9b0",   # leader
    "mono_green": "#b5cea8",   # follow
    "mono_yellow":"#dcdcaa",   # diff 正常
    "mono_red":   "#f44747",   # diff 超限

    # cam_view 边框
    "cam_idle_border": "#444",
    "cam_rec_border":  "#cc0000",
    "cam_bg": "#1a1a1a",

    # toast
    "toast_bg": "#c62828",
    "toast_fg": "#ffffff",
}


DARK_QSS = """
QMainWindow { background-color: #1e1e1e; color: #d4d4d4; }
QListWidget {
    background-color: #252526; color: #d4d4d4;
    border: none; padding: 8px;
    font-size: 14px;
}
QListWidget::item { padding: 8px; }
QListWidget::item:selected { background-color: #094771; color: white; }
QTabWidget::pane { border-top: 1px solid #444; }
QTabBar::tab {
    background: #2d2d30; color: #d4d4d4;
    padding: 8px 16px; border: 1px solid #444;
}
QTabBar::tab:selected { background: #094771; color: white; }
QStatusBar { background-color: #007acc; color: white; font-size: 12px; }
QPushButton {
    background: #3c3c3c; color: #d4d4d4;
    border: 1px solid #555; padding: 6px 12px; border-radius: 3px;
}
QPushButton:hover { background: #094771; }
QPushButton:disabled { background: #2a2a2a; color: #666; }
QLabel { color: #d4d4d4; }
"""

LIGHT_QSS = """
QMainWindow { background-color: #f5f5f5; color: #222; }
QListWidget {
    background-color: #ffffff; color: #222;
    border: none; padding: 8px;
    font-size: 14px;
}
QListWidget::item { padding: 8px; }
QListWidget::item:selected { background-color: #0078d4; color: white; }
QTabWidget::pane { border-top: 1px solid #ccc; }
QTabBar::tab {
    background: #eaeaea; color: #222;
    padding: 8px 16px; border: 1px solid #ccc;
}
QTabBar::tab:selected { background: #0078d4; color: white; }
QStatusBar { background-color: #0078d4; color: white; font-size: 12px; }
QPushButton {
    background: #ffffff; color: #222;
    border: 1px solid #aaa; padding: 6px 12px; border-radius: 3px;
}
QPushButton:hover { background: #0078d4; color: white; }
QPushButton:disabled { background: #e0e0e0; color: #888; }
QLabel { color: #222; }
"""


def apply_theme(app, theme: str = "dark"):
    """应用主题.重复调用必生效:先清 stylesheet,再 unpolish/polish 强制刷新已有 widget."""
    qss = LIGHT_QSS if theme == "light" else DARK_QSS
    # 先清空再设置,某些 Qt 版本对相同 stylesheet 重设会忽略,先清能强制重算
    app.setStyleSheet("")
    app.setStyleSheet(qss)
    # 遍历所有 widget 强制 repolish,确保已存在的 widget 重新拾取新样式
    try:
        for w in app.allWidgets():
            st = w.style()
            if st is not None:
                st.unpolish(w)
                st.polish(w)
            w.update()
    except Exception as e:
        print(f"[apply_theme repolish warn] {e!r}")
