"""只读枚举 USB-CAN 通道: 每个 channel 只 recv 1.5 s, 按 ID 段统计 (不发任何帧) —— 找哪个是从臂 / 主臂适配器。

对标: python-can `can.detect_available_configs` + candump 计数。
差异: 按 NERO ID 段归类 (主臂控制帧 0x151-0x15F/0x170, 从臂反馈 0x25X); agx_cando 必须关 loopback 才收得到总线帧
      (= pyAgxArm CanComm)。Windows agx_cando 通道号按枚举序, 重插会变, 每次插拔后重跑。
用法: python -m realstack.apps.can_enum [interface]   (默认 agx_cando; 运行时不能有别的进程占着适配器)
"""
from __future__ import annotations

import argparse
import collections
import sys
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m realstack can-enum",
        description="只读枚举 USB-CAN 通道 (按 NERO ID 段识别主臂 / 从臂)",
    )
    ap.add_argument("interface", nargs="?", default="agx_cando", help="python-can 接口名 (默认 agx_cando)")
    a = ap.parse_args(argv)
    import can
    iface = a.interface
    for ch in range(4):
        try:
            bus = can.Bus(interface=iface, channel=str(ch), bitrate=1_000_000,
                          receive_own_messages=False, local_loopback=False)
        except Exception as e:  # noqa: BLE001
            print(f"channel {ch}: 打不开 ({type(e).__name__}: {str(e)[:80]})")
            continue
        cnt: collections.Counter = collections.Counter()
        t0 = time.time()
        try:
            while time.time() - t0 < 1.5:
                m = bus.recv(0.1)
                if m is None:
                    continue
                a = m.arbitration_id
                cnt["主臂控制帧" if (0x150 <= a <= 0x15F or a == 0x170) else
                    "从臂反馈0x25X" if 0x250 <= a <= 0x25F else "其它"] += 1
        finally:
            bus.shutdown()
        role = ("<- 主臂" if cnt["主臂控制帧"] and not cnt["从臂反馈0x25X"] else
                "<- 从臂" if cnt["从臂反馈0x25X"] and not cnt["主臂控制帧"] else
                "<- 主从共总线 (固件联动接法)" if cnt["主臂控制帧"] else "")
        print(f"channel {ch}: {sum(cnt.values())} 帧/1.5s {dict(cnt)} {role}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
