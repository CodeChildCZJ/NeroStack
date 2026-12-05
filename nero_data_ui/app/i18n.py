"""极简 i18n — dict-based,启动时读 AppState.language,切换语言后需重启 UI 生效.

设计选择(2026-06-05):
* 不引入 Qt linguist / pyqt6 内建 QTranslator(动态切换需要全 UI walk 重设
  setText / setWindowTitle / setToolTip,改动面太大,投入产出比低)。
* 单纯 dict 查表,key 是英文 short id;zh 翻译给中文用户;en 直接 fallback 到
  default 或 key 本身(英文)。
* AppState.language 在 UI 启动时被读入 _CURRENT_LANG;Settings 切换后写盘 +
  弹"请重启 UI"对话框,不动现有 widget。

调用方式:
    from nero_data_ui.app.i18n import tr
    btn.setText(tr("connect"))            # 自动从 _CURRENT_LANG 翻译
    btn.setText(tr("connect", "Connect")) # 没翻译时 fallback 到 default

新增翻译只需在 _DICT 里加 key + zh 译文。覆盖率不必 100%:
* P0(已覆盖):侧边栏 / 状态文字 / 录制 3 按钮 / 主要弹窗按钮 / Tools tab 名
* P1(可后续补):error 详情、log、tooltip、Settings 内部 label
"""
from typing import Optional


# 默认中文翻译。key 取英文短 id,value 是 zh 显示文本。
# 若 _CURRENT_LANG == "en",直接返回 default(或 key 自身)。
_DICT_ZH = {
    # ── 侧边栏模块 ──
    "module.capture": "采集",
    "module.dataset": "数据集",
    "module.tools": "工具",

    # ── 左下角硬件按钮 + 状态 ──
    "hw.connect": "连接硬件",
    "hw.reconnect": "重连",
    "hw.disconnect": "断开",
    "hw.state.connected": "已连接",
    "hw.state.connecting": "连接中...",
    "hw.state.disconnected": "未连接",
    "hw.state.error": "连接异常",
    "hw.state.probing": "探测 USB-CAN...",
    "hw.action.connecting": "正在连接...",
    "hw.action.reconnecting": "正在重连...",
    "hw.action.disconnecting": "正在断开...",

    # ── 录制按钮 ──
    "rec.start": "● 开始录制  [SPACE]",
    "rec.stop_save": "■ 停止并保存  [SPACE]",
    "rec.pause": "⏸ 暂停  [SPACE]",
    "rec.resume": "▶ 继续录制  [SPACE]",
    "rec.saving": "正在保存...",
    "rec.save": "保存  [S]",
    "rec.save_retry": "重试保存  [S]",
    "rec.discard": "丢弃  [BKSP]",

    # ── 录制状态徽章 ──
    "rec.badge.idle": "待机",
    "rec.badge.recording": "● 录制中",
    "rec.badge.paused": "⏸ 已暂停",
    "rec.badge.saving": "保存中",
    "rec.badge.failed": "⚠ 保存失败",

    # ── header 字段 ──
    "header.task": "任务",
    "header.saved": "已保存",
    "header.this_ep": "本条",
    "header.last_save": "上次保存",
    "header.last_save_none": "上次保存: -",
    "header.last_save_ago": "上次保存: {n}s 前",
    "header.no_episode": "尚无 episode",
    "header.keys_hint": "[SPACE] 开始/停止保存  ·  [BKSP] 丢弃  ·  [H/G] 停住/恢复  ·  [ESC] 退出",

    # ── 状态栏 lamp ──
    "lamp.can": "CAN",
    "lamp.can_disconnected": "CAN 断开",
    "lamp.wrist": "腕部",
    "lamp.wrist_reconnecting": "腕部 重连中",
    "lamp.high": "高位",
    "lamp.high_reconnecting": "高位 重连中",
    "lamp.ms": "主从",

    # ── 主窗口 / Capture 子 tab ──
    "window.title": "NERO 数据采集器",
    "tab.live_view": "实时预览",
    "tab.health": "健康",

    # ── Dataset 子 tab ──
    "tab.browser": "浏览",
    "tab.stats": "统计",
    "btn.open": "📂 打开",
    "btn.refresh": "🔄 刷新",
    "btn.rename": "✏ 改名",
    "btn.delete": "🗑 删除",
    "btn.fullscreen": "▶ 全屏",

    # ── Tools 子 tab ──
    "tab.settings": "设置",
    "tab.cam_calib": "相机标定",
    "tab.diagnostic": "诊断",
    "tab.maintenance": "维护",
    "tab.exporter": "导出",
    "tab.help": "📖 用户手册",

    # ── 通用按钮 / 弹窗 ──
    "btn.apply": "💾 应用",
    "btn.reset_defaults": "↩ 重置默认值",
    "btn.save_and_exit": "保存并退出",
    "btn.discard_and_exit": "丢弃并退出",
    "btn.cancel": "取消",
    "btn.retry_save": "重试保存",
    "btn.discard_and_close": "丢弃并关闭",
    "btn.cancel_close": "取消关闭",
    "btn.wait_hw": "等硬件恢复后继续",
    "btn.save_current_ep": "保存当前 episode",
    "btn.discard_current_ep": "丢弃当前 episode",

    # ── 弹窗标题 / 消息 ──
    "dlg.title.unsaved": "录制未保存",
    "dlg.title.save_failed": "保存失败",
    "dlg.title.save_in_progress": "保存仍在进行",
    "dlg.title.recording_unfinished": "录制未结束",
    "dlg.title.hw_interrupted": "硬件中断,录制已暂停",
    "dlg.title.low_fps": "低帧率告警",
    "dlg.title.prev_unhandled": "上一条尚未处理",
    "dlg.title.rec_op_failed": "录制操作失败",
    "dlg.title.high_diff": "主从偏差较大",
    "dlg.title.dataset_switched": "Dataset 已自动切换",
    "dlg.title.finalize_dataset": "生成 dataset 统计 (stats.json)?",
    "dlg.title.finalize_timeout": "Finalize 超时",
    "dlg.title.stats_failed": "stats.json 生成失败",
    "dlg.title.lang_changed": "语言已切换",
    "dlg.msg.recording_unfinished_hw_prefix": "当前 episode 未结束",
    "dlg.msg.save_or_discard_first": "请先 SAVE 或 DISCARD 当前 episode,再断开/重连硬件。",
    "dlg.msg.lang_changed": (
        "语言设置已保存到 config.json。\n\n"
        "请关闭 UI(ESC 或点 X)并重新启动以让新语言生效。\n"
        "本次会话仍使用原语言显示。"
    ),

    # ── Settings 内部 ──
    "settings.section.capture": "采集默认值",
    "settings.section.recording": "录制行为",
    "settings.section.ui": "界面",
    "settings.fps_default": "默认 FPS",
    "settings.dataset_dir": "数据集目录",
    "settings.task": "任务描述",
    "settings.cam_mapping": "相机映射文件",
    "settings.can_channel": "CAN 通道",
    "settings.theme": "主题",
    "settings.language": "语言",
    "settings.target_eps": "目标 episode 数",
    "settings.target_secs": "每条 episode 期望时长",
    "settings.warn_low_fps": "低 fps 告警 (< 25)",
    "settings.auto_discard_short": "自动丢弃太短 episode (< 3s)",
    "settings.show_details_default": "默认展开详情面板",

    # ── Maintenance ──
    "maint.finalize_btn": "🔧 Finalize 当前 dataset",
    "maint.refresh_ep_btn": "🔄 刷新 episode 数",
    "maint.switch_btn": "📂 切到另一个 dataset...",
}


# 当前语言,启动时由 set_language() 设置
_CURRENT_LANG: str = "zh"


def set_language(lang: str) -> None:
    """启动时由 main_window 调一次,把 AppState.language 推给 i18n 模块.

    切换语言后真正生效需要重启 UI(各 widget 只在构造时调 tr())。
    """
    global _CURRENT_LANG
    _CURRENT_LANG = (lang or "zh").lower()


def current_language() -> str:
    return _CURRENT_LANG


def tr(key: str, default: Optional[str] = None) -> str:
    """翻译查表.

    * lang == "zh": 优先 _DICT_ZH[key];找不到 fallback 到 default 或 key。
    * lang == "en"(或其它): 直接返回 default 或 key (英文 fallback)。

    设计:key 习惯用英文短 id(如 "btn.apply"),default 给英文显示文本,
    缺翻译时英文用户看 default,中文用户看 key 自身(肯定眼睛能看出来,
    方便后续补翻译)。
    """
    if _CURRENT_LANG == "zh":
        v = _DICT_ZH.get(key)
        if v is not None:
            return v
        return default if default is not None else key
    # en 或其它:直接走 default
    return default if default is not None else key
