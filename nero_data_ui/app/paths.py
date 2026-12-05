"""数据目录路径工具.

DATA_ROOT 优先级:
  1. 环境变量 NERO_DATA_DIR
  2. 项目根目录下的 nero_data/ (若存在)
  3. 相邻 legacy 工作区 ../../real_machine/nero_data/ (若存在, 兼容拆仓后的老数据目录)
  4. 项目根目录下的 nero_data/ (兜底)
"""
import os
from pathlib import Path


def get_data_root() -> Path:
    env = os.environ.get("NERO_DATA_DIR")
    if env:
        return Path(env)
    project_root = Path(__file__).resolve().parent.parent.parent
    local = project_root / "nero_data"
    if local.exists():
        return local
    # 兼容拆仓布局: <workspace>/repos/NeroStack 与 <workspace>/real_machine/nero_data
    sibling = project_root.parent.parent / "real_machine" / "nero_data"
    if sibling.exists():
        return sibling
    return local


DATA_ROOT = get_data_root()
CAM_MAPPING_FILE = DATA_ROOT / "cam_mapping.json"


def ensure_data_root() -> Path:
    """惰性 mkdir,首次访问时创建."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    return DATA_ROOT
