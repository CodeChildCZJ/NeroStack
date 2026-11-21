"""CAN bus 启动健康探测 — 子进程跑.

为什么用子进程:Windows 上 USB-CAN 句柄残留时,agx_cando.bus._open_device
失败后调 _close_handles 会 heap corruption (0xc0000374) 直接崩进程,
Python try/except 拦不住(SDK native crash).放主进程 = UI 跟着崩 = 没法弹提示.
子进程崩了 → exit code != 0,主进程读 exit code 弹友好对话框,引导用户重插.

使用:
    python -m nero_data_ui.app.can_probe <channel>
    exit code:
      0 = CAN bus 可用
      非 0 = 失败 / 崩(stderr 写 reason,主进程读取展示)
"""
import logging
import sys

# 屏蔽 python-can BusABC.__del__ 的 "not properly shut down" 警告 —
# 子进程退出 GC 时一定会打,但这是子进程清理痕迹,与真实错误无关,
# 主进程读 stderr 时会把它误当真错。改用 ERROR 级别 + 只让我们的真错出 stderr。
logging.getLogger("can").setLevel(logging.ERROR)
logging.getLogger("can.bus").setLevel(logging.ERROR)


def probe(channel: str = "0") -> int:
    try:
        from pyAgxArm import create_agx_arm_config, ArmModel, NeroFW, AgxArmFactory
        cfg = create_agx_arm_config(
            robot=ArmModel.NERO,
            firmeware_version=NeroFW.V112,
            interface="agx_cando",
            channel=channel,
        )
        robot = AgxArmFactory.create_arm(cfg)
        robot.connect()
        # 主动 disconnect 释放,避免 GC 时的 warning
        try:
            robot.disconnect()
        except Exception:
            pass
        return 0
    except Exception as e:
        # 取异常本身作为主进程展示的真错,不要让 GC warning 覆盖
        msg = type(e).__name__ + ": " + str(e)
        # 单行 + 标记,主进程可识别
        sys.stderr.write("PROBE_ERR: " + msg.replace("\n", " | ") + "\n")
        sys.stderr.flush()
        return 2


if __name__ == "__main__":
    ch = sys.argv[1] if len(sys.argv) > 1 else "0"
    sys.exit(probe(ch))
