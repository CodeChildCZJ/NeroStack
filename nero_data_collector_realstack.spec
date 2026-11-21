"""PyInstaller spec for NERO Data Collector — realstack 硬件后端版 (Plan 3 Task 8)。

对标: nero_data_collector.spec (旧 exe 打包配置, 本文件由它复制而来, DLL / ICU / Qt runtime 处理逐条照抄)。
差异:
  * 产出 dist/nero_data_collector_realstack/nero_data_collector_realstack.exe; 旧 dist/nero_data_collector 不动。
  * 默认硬件后端 = realstack: 不写 runtime hook, 由 nero_data_ui/controllers/backend_select.py 按冻结 exe 文件名含
    "realstack" 判定 (环境变量 NERO_UI_BACKEND / config.json 的 hardware_backend 仍可覆盖, 设置页可切回 legacy)。
  * 额外打包 realstack 包 (collect_submodules, 不含 realstack.tests) + pydantic / yaml (realstack 配置) +
    nero_data_ui 的 realstack 适配层 (backend_select 里是惰性 import, PyInstaller 静态分析看不到)。
    legacy 依赖 (data_pipeline) 照旧打包: 设置里切回 legacy 也能跑。

构建 (在仓库根):
  & "D:/anaconda/envs/new_machine/python.exe" -m PyInstaller nero_data_collector_realstack.spec --noconfirm
"""
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None

PROJECT_ROOT = Path(SPECPATH).resolve()
SITE_PACKAGES = Path(r"D:\anaconda\envs\new_machine\lib\site-packages")


# -----------------------------------------------------------------------------
# hidden imports — LeRobot / NERO SDK / Qt / parquet / mp4 都有 dynamic import
# -----------------------------------------------------------------------------
hidden_imports = [
    # LeRobot 内部 dynamic import
    'lerobot.common.datasets.lerobot_dataset',
    'lerobot.common.datasets.compute_stats',
    'lerobot.common.datasets.utils',
    'lerobot.common.datasets.video_utils',
    'lerobot.common.datasets.image_writer',
    # pyAgxArm / agx_cando — NERO 厂商 SDK,native dll
    'pyAgxArm',
    'agx_cando',
    'agx_cando.bus',
    'agx_cando.dll',
    # python-can / can backends
    'can',
    'can.interface',
    # PyQt6 子模块
    'PyQt6.QtCore',
    'PyQt6.QtWidgets',
    'PyQt6.QtGui',
    # pyarrow / datasets (LeRobot 写 parquet 用)
    'pyarrow.parquet',
    'datasets',
    # av (pyav 写 mp4)
    'av',
    # huggingface_hub
    'huggingface_hub',
    # 项目自己
    'data_pipeline',
    'data_pipeline.core',
    'data_pipeline.core.can_streamer',
    'data_pipeline.core.cam_streamer',
    'data_pipeline.core.recorder',
    'nero_data_ui',
    # realstack 后端 (backend_select 惰性 import)
    'nero_data_ui.controllers.backend_select',
    'nero_data_ui.controllers.hardware_manager_realstack',
    'nero_data_ui.controllers.recorder_controller_realstack',
    'realstack',
    'pydantic',
    'yaml',
    'cv2',
]

try:
    hidden_imports += [m for m in collect_submodules('realstack')
                       if not (m == 'realstack.tests' or m.startswith('realstack.tests.'))]
except Exception as e:
    print(f"[spec] collect_submodules(realstack) failed: {e}")

# pyAgxArm 整包 collect(下面 collect_all 已覆盖,但显式 collect_submodules 兜底)
try:
    hidden_imports += collect_submodules('pyAgxArm')
except Exception as e:
    print(f"[spec] collect_submodules(pyAgxArm) failed: {e}")


# -----------------------------------------------------------------------------
# data files — markdown / json / 任何运行需要的资源
# -----------------------------------------------------------------------------
datas = [
    ('nero_data_ui/modules/tools/user_manual_zh.md', 'nero_data_ui/modules/tools'),
    # 2026-11-10 software_teleop: UI 用 load_profile("collect_software_fast") -> realstack/profiles/*.yaml, profile 里
    # joint_limits_file / safe_home_file 指向 realstack/calib/*.yaml (相对 profile 文件解析), 都得随包
    ('realstack/profiles/*.yaml', 'realstack/profiles'),
    ('realstack/calib/*.yaml', 'realstack/calib'),
]


# -----------------------------------------------------------------------------
# binaries — NERO SDK 内的 native dll
# 注意:agx_cando 把 dll 放在 bin/x64/ 下,要保持子目录结构,否则 dll.py 找不到。
# 用 as_posix() 规避 Windows 反斜杠在 PyInstaller TOC 里的歧义。
# -----------------------------------------------------------------------------
binaries = []
agx_cando_bin = SITE_PACKAGES / "agx_cando" / "bin"
if agx_cando_bin.exists():
    for dll in agx_cando_bin.rglob("*.dll"):
        rel_dir = dll.parent.relative_to(SITE_PACKAGES / "agx_cando")
        dest_dir = (Path("agx_cando") / rel_dir).as_posix()
        binaries.append((str(dll), dest_dir))
        print(f"[spec] agx_cando dll: {dll.name} -> {dest_dir}")
else:
    print(f"[spec] WARN: agx_cando bin dir not found at {agx_cando_bin}")

# ------------------------------------------------------------------
# Qt 6.11 runtime DLLs — PyInstaller 6.20 的 PyQt6 hook 漏抓的几个
# 必需 VC++ runtime:
#   concrt140.dll, vccorlib140.dll, vcruntime140_threads.dll,
#   msvcp140_atomic_wait.dll, msvcp140_codecvt_ids.dll
# 不加这些 → QtCore.pyd import 时 Qt6Core.dll 报
# "找不到指定的程序" (ERROR_PROC_NOT_FOUND).
# 一律塞到 PyQt6/Qt6/bin/(QtCore.pyd 的搜索位置).
#
# 第二个坑:conda env 根目录的 msvcp140.dll/vcruntime140.dll 是
# 14.44.35208,但 PyQt6 wheel 自带的是 14.44.35211。PyInstaller 默认
# 把 conda 根的版本塞到 _internal/ 根,Windows DLL loader 优先从
# exe 同目录(即 _internal)加载,导致 Qt6Core.dll 拿到旧版 MSVCP140 →
# 缺新版的 entry point。把 Qt6/bin 里 14.44.35211 的版本同时复制到
# _internal/ 根覆盖旧版,确保 Qt6 拿到匹配版本。
# ------------------------------------------------------------------
pyqt6_bin = SITE_PACKAGES / "PyQt6" / "Qt6" / "bin"
_runtime_dlls = [
    "concrt140.dll", "vccorlib140.dll", "vcruntime140_threads.dll",
    "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll",
]
for dll_name in _runtime_dlls:
    src = pyqt6_bin / dll_name
    if src.exists():
        # 同时塞到 PyQt6/Qt6/bin/ (find_qt 找的位置) 和 _internal 根(覆盖旧版)
        binaries.append((str(src), "PyQt6/Qt6/bin"))
        binaries.append((str(src), "."))
        print(f"[spec] Qt runtime dll: {dll_name}")
    else:
        print(f"[spec] WARN: Qt runtime dll missing in source: {dll_name}")

# 主 VC runtime 也要覆盖 — Qt6Core 依赖的 MSVCP140/VCRUNTIME140 必须是
# 14.44.35211 版本,conda 根的 14.44.35208 缺新 entry point。
for dll_name in ["MSVCP140.dll", "MSVCP140_1.dll", "MSVCP140_2.dll",
                 "VCRUNTIME140.dll", "VCRUNTIME140_1.dll"]:
    src = pyqt6_bin / dll_name
    if src.exists():
        binaries.append((str(src), "."))  # 放 _internal 根,优先级最高
        print(f"[spec] VC runtime override: {dll_name} (14.44.35211)")


# -----------------------------------------------------------------------------
# collect_all 提前 — 把所有包内 .json/.yaml/.dll 合并到 datas/binaries/hidden,
# 再传给 Analysis。重要:必须在 Analysis 之前 collect,否则 collect_all 返回的
# 2-tuple (src, dest) 直接拼到 a.binaries(已经是 3-tuple TOC)会触发
# "not enough values to unpack" 错误。
# -----------------------------------------------------------------------------
# 注意:不要 collect_all('PyQt6')! PyInstaller 自带 PyQt6 hook 会正确部署整套 Qt6,
# 再调 collect_all 会把同名 Qt6Core.dll 等覆盖成只有几百字节的 stub(PyQt6 包目录里
# 那些只是占位),运行时 ImportError: DLL load failed while importing QtCore。
for pkg in ['lerobot', 'agx_cando', 'pyAgxArm', 'av', 'datasets',
            'huggingface_hub', 'pyarrow']:
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hidden_imports += h
        print(f"[spec] collect_all({pkg}): {len(d)} datas, {len(b)} binaries, {len(h)} hidden")
    except Exception as e:
        print(f"[spec] collect_all({pkg}) failed: {e}")


# -----------------------------------------------------------------------------
# Analysis
# -----------------------------------------------------------------------------
a = Analysis(
    ['nero_data_ui/main.py'],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        'matplotlib',   # LeRobot 训练才用,采集不用
        'tkinter',
        'jupyter',
        'IPython',
        'pytest',
        'notebook',
        'ipykernel',
        'sphinx',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)


pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

# ------------------------------------------------------------------
# 关键修复:剔除 conda 版 icuuc.dll/icudt73.dll
#
# conda env 的 icuuc.dll 是 ICU 73 包,所有符号都带 _73 后缀
# (UCNV_TO_U_CALLBACK_SUBSTITUTE_73、ucnv_open_73...)。但 PyQt6 wheel
# 自带的 Qt6Core.dll 6.11 链接的是 Windows 10 自带的 C:\Windows\System32\icuuc.dll
# (542 个无后缀符号 — UCNV_TO_U_CALLBACK_SUBSTITUTE、ucnv_open...)。
#
# PyInstaller 默认把 conda 的 icuuc.dll 收进 bundle 根,Windows DLL loader 优先
# 加载 bundle 同名 DLL → Qt6Core 找不到 ucnv_open → ERROR_PROC_NOT_FOUND (127)
# → "ImportError: DLL load failed while importing QtCore: 找不到指定的程序".
#
# 解决:从 binaries 表删 icuuc.dll/icudt73.dll/icuin*.dll/icuio*.dll
# (它们都是 conda 的 ICU 73 包,Qt 不需要),让 system32 的 icuuc.dll 起作用。
# ------------------------------------------------------------------
def _strip_icu(toc):
    return [(dest, src, kind) for dest, src, kind in toc
            if not Path(dest).name.lower().startswith(("icuuc", "icudt", "icuin", "icuio", "icutu"))]


_icu_before = len(a.binaries)
a.binaries = _strip_icu(a.binaries)
_icu_after = len(a.binaries)
print(f"[spec] stripped conda ICU dlls: {_icu_before - _icu_after} dlls removed "
      f"(让 Windows system32 icuuc.dll 生效)")

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='nero_data_collector_realstack',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,           # Windows Defender 容易误报 UPX 压缩的 exe
    console=False,       # !!! 关键:不显示 cmd 黑窗
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='nero_data_collector_realstack',
)
