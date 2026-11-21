"""数据目录路径工具.

DATA_ROOT 优先级:
  1. 环境变量 NERO_DATA_DIR
  2. 项目根目录下的 nero_data/(项目根 = main.py 父父目录)
"""
import os
from pathlib import Path


def get_data_root() -> Path:
    env = os.environ.get("NERO_DATA_DIR")
    if env:
        return Path(env)
    # 项目根 = paths.py 所在 nero_data_ui/app/ 的 ../..
    project_root = Path(__file__).resolve().parent.parent.parent
    return project_root / "nero_data"


DATA_ROOT = get_data_root()
CAM_MAPPING_FILE = DATA_ROOT / "cam_mapping.json"


def ensure_data_root() -> Path:
    """惰性 mkdir,首次访问时创建."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    return DATA_ROOT
