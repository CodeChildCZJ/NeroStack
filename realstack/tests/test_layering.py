"""分层依赖测试: 强制 realstack 各层只能依赖允许的下层, 且不得 import 旧代码。

对标: import-linter 风格的 layer contracts。
差异: 用 ast 自扫描, 无额外依赖; 跳过 tests/ 目录。
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # realstack/

ALLOWED = {
    "core": set(), "config": {"core"}, "hw": {"core", "config"},
    # dynamics (重力矩模型, 纯 numpy + 读 calib/nero_urdf): 无层依赖; 供 control (MIT 重力补偿) / apps 用。
    "dynamics": set(),
    "control": {"core", "config", "hw", "dynamics"}, "perception": {"core", "config", "hw"},
    "safety": {"core", "config"}, "eval": {"core", "config"},
    "policy": {"core", "config", "hw", "control", "safety", "perception"},
    # Plan 3 T7: + collect / eval 专为 rollout 导出器 (flywheel/export.py) 而加: 复用 collect 的写盘器与 eval 的
    # outcome 约定 (FAILURE_TYPES); collect 与 eval 都不 import flywheel, 不成环。
    "flywheel": {"core", "config", "hw", "perception", "collect", "eval"},
    "collect": {"core", "config", "hw", "perception"},
    "rpent": {"core"},  # transport-neutral contracts; execution dependencies arrive via callbacks
    "apps": {"core", "config", "hw", "control", "safety", "perception",
             "policy", "eval", "flywheel", "collect", "dynamics", "rpent"},
}
FORBIDDEN_TOP = {"vla", "experiments", "data_pipeline", "nero_data_ui"}


def _modules():
    for layer in ALLOWED:
        for py in sorted((ROOT / layer).rglob("*.py")):
            yield layer, py


def _imports_from_source(src: str, pkg: list):
    """yield 绝对点路径模块名; pkg = 该文件所在包的点路径列表, 如 ["realstack","core"]。"""
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                up = pkg[: len(pkg) - (node.level - 1)]
                base = ".".join(up + ([node.module] if node.module else []))
            yield base
            if base in ("realstack", ""):  # from realstack import policy: 名字本身是层
                for a in node.names:
                    yield f"realstack.{a.name}" if base else a.name
            elif not node.module:  # from . import x / from .. import x
                for a in node.names:
                    yield f"{base}.{a.name}"


def _imports(py: Path):
    pkg = ["realstack"] + list(py.relative_to(ROOT).parent.parts)
    return _imports_from_source(py.read_text(encoding="utf-8"), pkg)


def _violations(layer: str, mods):
    bad = []
    for mod in mods:
        parts = mod.split(".")
        if parts[0] == "realstack" and len(parts) > 1:
            dep = parts[1]
            if dep != layer and dep not in ALLOWED[layer]:
                bad.append(f"{layer} -> {dep} ({mod})")
    return bad


def test_every_subdir_is_a_declared_layer():
    dirs = {d.name for d in ROOT.iterdir()
            if d.is_dir() and d.name not in ("tests", "__pycache__", "profiles", "calib", "docs")}  # 纯数据/文档目录
    assert dirs <= set(ALLOWED), f"未声明的层: {sorted(dirs - set(ALLOWED))}"


def test_scanner_catches_from_realstack_import_layer():
    src = "from realstack import policy\n"
    assert _violations("core", _imports_from_source(src, ["realstack", "core"]))
    src2 = "from .. import policy\n"
    assert _violations("core", _imports_from_source(src2, ["realstack", "core"]))
    assert not _violations("apps", _imports_from_source(src, ["realstack", "apps"]))


def test_layer_imports_respect_allowed_map():
    bad = []
    for layer, py in _modules():
        bad += [f"{py.relative_to(ROOT)}: {v}" for v in _violations(layer, _imports(py))]
    assert not bad, "\n".join(bad)


def test_no_legacy_imports():
    bad = []
    for layer, py in _modules():
        for mod in _imports(py):
            if mod.split(".")[0] in FORBIDDEN_TOP:
                bad.append(f"{py.relative_to(ROOT)}: {mod}")
    assert not bad, "\n".join(bad)
