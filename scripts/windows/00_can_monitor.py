"""读 candleLight 上 NERO 推的 CAN 帧，验证物理链路通。

用法：
    python can_monitor.py
依赖：
    pip install python-can pyusb libusb-package gs-usb
"""
import usb.backend.libusb1
import libusb_package
import can
import gs_usb.gs_usb as _gs

# candleLight 的 USB VID/PID（所有 candleLight 设备都一样）
CANDLELIGHT_VID = 0x1d50
CANDLELIGHT_PID = 0x606f

# 让 pyusb 用 libusb-package 自带的 libusb1.dll
_backend = usb.backend.libusb1.get_backend(find_library=libusb_package.find_library)


def _patched_scan():
    """覆盖 gs_usb.scan 让它带上 libusb backend。"""
    import usb.core
    devs = list(usb.core.find(
        find_all=True,
        idVendor=CANDLELIGHT_VID,
        idProduct=CANDLELIGHT_PID,
        backend=_backend,
    ))
    print(f"[debug] found {len(devs)} candleLight device(s)")
    return [_gs.GsUsb(d) for d in devs]


_gs.GsUsb.scan = staticmethod(_patched_scan)

bus = can.Bus(interface="gs_usb", channel=0, bitrate=1_000_000)
print("Listening on CAN at 1 Mbps... (Ctrl+C to stop)")
try:
    for msg in bus:
        print(f"ID: 0x{msg.arbitration_id:03X}  DLC: {msg.dlc}  Data: {msg.data.hex()}")
except KeyboardInterrupt:
    bus.shutdown()
