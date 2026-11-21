# Windows 调试脚本（candleLight + pyAgxArm）

按编号顺序跑，每一步通过再跑下一步。

## 前置

PowerShell 里跑一次：

```powershell
# CAN 通信基础库
pip install python-can pyusb libusb-package gs-usb

# AgileX 官方插件（让 python-can 支持 candleLight 在 Windows 上的协议）
git clone https://github.com/agilexrobotics/python-can-agx-cando.git
cd python-can-agx-cando
pip install .
cd ..

# pyAgxArm SDK
git clone https://github.com/agilexrobotics/pyAgxArm.git
cd pyAgxArm
pip install .
cd ..
```

## 脚本一览

| # | 文件 | 干什么 |
|---|---|---|
| 00 | `00_can_monitor.py` | 单纯读 CAN 帧，验证 candleLight + NERO 物理链路。**不依赖 pyAgxArm** |
| 01 | `01_check_firmware.py` | 查 NERO 固件版本，决定 `NeroFW` 常量选哪个 |
| 02 | `02_diagnose.py` | 读 arm_status + 各关节驱动器错误码 + 软限位余量。**出问题第一时间跑这个** |
| 03 | `03_try_move_j.py [delta]` | 安全的 +0.05 rad 小幅 move_j 测试，含速度限制 30%、软限位预检、3 秒倒计时 |

## 典型调试流程

```
1. 上电 NERO，看灯绿
2. 连热点 agx-7ax-XXX 或网口 10.90.0.150，浏览器登 admin/123456
3. web UI 里打开 "CAN 推送"
4. python 00_can_monitor.py  → 看到 0x251~0x257 帧 = 物理通
5. python 01_check_firmware.py  → 拿到固件版本
6. python 02_diagnose.py  → 确认状态 Normal，无超限
7. python 03_try_move_j.py 0.05  → 安全小动作
```

## 出问题第一时间

| 现象 | 先跑 |
|---|---|
| move_j 没动 / 异常 | `02_diagnose.py` 看 arm_status |
| 连不上 / enable 失败 | `00_can_monitor.py` 看 CAN 数据有没有 |
| 不确定固件版本 | `01_check_firmware.py` |

## 关键安全提示

- **目标 `move_j` 前必须周围空旷，手放急停**
- **第一次跑用 `set_speed_percent(30)` 限制 30% 速度**（脚本 03 已加）
- **关节超限时 NERO 会进入保护，所有 move 指令被忽略**（脚本 03 会先做预检）
- **如果臂"卡死"不响应**：web UI 里"清错"或断电重启
