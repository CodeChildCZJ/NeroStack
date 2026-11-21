"""python -m realstack 入口。

对标: ros2 run / lerobot-record 的入口脚本; 差异: 无。
"""
import sys

from realstack.apps.cli import main

if __name__ == "__main__":
    sys.exit(main())
