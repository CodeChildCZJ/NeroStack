# NERO 固件检查 + 升级流程

> 来源：`refs/web_docs/upgrade_nero_v1.11.md`（实际是 V1.121 升级教程）+ `refs/repos/pyAgxArm/docs/nero/firmware_reference.md`
> 起因：链接文件 md 明确警告：**NERO 固件 2.0.5 / 2.0.6 必须升级到 2.0.7，否则会导致严重问题**

---

## TL;DR

1. 用任何一种办法查关节固件版本
2. 是 V2.0.5 / V2.0.6 → **立即升级**，按本文步骤
3. 其它版本 → 按 `firmware_reference.md` 选 `NeroFW` 常量即可

---

## 一、查固件版本（三选一）

### 办法 A：用 SDK 查（最快）

```python
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

robot = AgxArmFactory.create_arm(
    create_agx_arm_config(
        robot=ArmModel.NERO,
        firmeware_version=NeroFW.DEFAULT,
        interface="socketcan",
        channel="can0",
    )
)
robot.connect()
print("Firmware:", robot.get_firmware())
```

### 办法 B：web UI（WiFi 热点）

1. PC 连接热点 `agx-7ax-XXX`
2. 浏览器打开 `192.168.31.1`，默认账号 `admin / 123456`
3. 左侧 `UPGRADE` → 看 `CURRENT VERSION`（软件版本）
4. `UPGRADE` → `FIRMWARE UPGRADE` → `UPGRADE MODE` → 查每个关节的 `VERSION`（关节固件）

### 办法 C：以太网直连

- 把网线插到 NERO 的 LAN 口，PC 设静态 IP `10.90.0.x/24`
- 浏览器打开 `10.90.0.150`

---

## 二、判断要不要升

| 当前关节固件 | 严重程度 | 处理 |
|---|---|---|
| **V2.0.5 / V2.0.6** | 🔴 必须升 | 走第三节升级流程 |
| V2.0.7 | ✅ 正常 | 不动 |
| V1.x | ⚠️ | 升级文档说"不适用主机升级，需联系技术支持" |

SDK 侧的版本对照（决定 `NeroFW` 选哪个）：

| 软件版本（`get_firmware()`） | `NeroFW` 常量 |
|---|---|
| 1.12 及以上 | `NeroFW.V112` |
| 1.11 | `NeroFW.V111` |
| 1.10 及以下 | `NeroFW.DEFAULT` |

---

## 三、升级流程（必须按顺序）

### Step 1: 软件升级

```
web UI → UPGRADE → SOFTWARE UPGRADE → UPLOAD PACKAGE
上传：PATCH_NERO_V1.0_V1.11_V1.121.tar
→ UPGRADE NOW → 等待 → REBOOT SYSTEM
重启后 CURRENT VERSION 应该是 1.121
```

### Step 2: 关节固件升级

```
web UI → UPGRADE → FIRMWARE UPGRADE → UPGRADE MODE
→ UPLOAD FIRMWARE → 选 PIP7_DRVV2.0.7-g56ed3c3_20260519_161906.bin
→ SELECT JOINT: ALL TARGETS → CONFIRM
等待进度到 100%
```

### Step 3: 夹爪固件升级（有夹爪才做）

```
同一界面，上传 JXB2_DRVV2.0.7-g56ed3c3_20260519_161455.bin
→ SELECT NODE A → UPGRADE
⚠️ 升级模式下夹爪 ID 必须显示为 A，否则要先改 ID
```

### Step 4: 验证

```
退出升级模式 → 重新进入升级模式
确认所有节点 VERSION 都是 2.0.7 → 退出升级模式
```

---

## 四、注意事项（红字）

- **整个升级过程不能断电**
- **首次软件升级可能失败**（升级脚本本身被替换），失败后再点一次 UPGRADE 即可
- 如果系统长时间没起来，需硬重启（断电再上）
- 夹爪固件若是 V1.X.X，不适用主机升级，联系松灵技术支持

---

## 五、本地资源

- `firmware/PIP7_DRVV2.0.7-g56ed3c3_20260519_161906.bin` ✅ 已就位（关节固件）
- `PATCH_NERO_V1.0_V1.11_V1.121.tar` ❌ **缺**，需从 Google Drive 下载：
  https://drive.google.com/drive/folders/1ihsuXN8VPyLi6lBqik9y6JbpTMA79n2A
- `JXB2_DRVV2.0.7-g56ed3c3_20260519_161455.bin` ❌ **缺**（夹爪固件），同上 Google Drive

下载时走 10001/10002 代理：
```bash
curl -L -x http://127.0.0.1:10001 -o file.bin "<url>"
```

---

## 六、相关代码

- `scripts/check_firmware.py` — 跑就能查固件
