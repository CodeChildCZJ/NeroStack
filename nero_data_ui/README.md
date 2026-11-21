# NERO Data UI

Unified PyQt6 desktop application for NERO data pipeline.

## Install

```powershell
conda activate new_machine
pip install -r nero_data_ui/requirements_ui.txt
```

## Run

```powershell
python -m nero_data_ui
```

## Spec

See `docs/superpowers/specs/2026-06-04-unified-pyqt-ui-design.md`

## 硬件后端: legacy (默认) / realstack (Plan 3 Task 8)

- 选择优先级 (ruling P3-R5): 环境变量 `NERO_UI_BACKEND=legacy|realstack` > **exe 身份** (新 exe
  `dist/nero_data_collector_realstack` 永远 realstack, 旧 exe `dist/nero_data_collector` 永远 legacy) >
  `~/.nero_data_ui/config.json` 的 `hardware_backend` (**只对源码运行 `python -m nero_data_ui` 生效**;
  Tools → Settings → Capture defaults → Hardware backend, 重启 UI 生效) > `legacy`。
  exe 里该设置项只读并注明"本 exe 固定为 X"; 两个 exe 共用 config.json, exe 不读这个键, 互不影响。
- **realstack 后端的采集模式 (2026-11-10)**: Settings → Capture defaults → Collect mode (realstack), 重启生效,
  存 config.json 的 `collect_mode` / `collect_profile`。
  - **software_teleop (默认)** — 新接线: 主臂接**单独的 USB-CAN**。= `realstack collect --profile collect_software_fast`
    (同一个 `SoftwareTeleopRig`): "🔌 连接" = 通道自动识别 + 总线身份核对 + **从臂使能** + 慢速对齐到主臂 + 对齐检查,
    之后控制循环 (100 Hz, streaming_js) 在后台线程把主臂读数经安全链转发给从臂。**启动不自动连接** (连接会动臂)。
    左下角红色 **HOLD [H]** / 恢复 [G] / 清故障 [X] (= 控制台 h / g / x)。对齐差 > `approach_max_deg` / 主臂读不到 /
    总线核对失败 → 弹窗给原因, 不连接。录制: START/SAVE/DISCARD 同旧; 只录 RUNNING + teleop 拍 (TeleopGate),
    数据集 fps = profile `collect.fps` (30); 录制中 HOLD / 循环停 → 自动暂停 (经过 HOLD 的条建议丢弃)。
    Health 页多 5 行: 模式 / 主臂总线 (通道) / 从臂总线 (通道) / 控制环频率 / 安全态。遥测 RunRecord 在
    `<DATA_ROOT>/realstack_runs/`。断开 / 关窗 = 停控制循环 → 停嗅探 → 释放 (不 disconnect, 从臂保持使能停在原位)。
  - **firmware_linkage** — 旧接线 (主从共总线固件联动), 下面的只读路径。
- firmware_linkage: 只读连接 (robot.connect + init_effector, 不 enable / 不改联动) + CanSniffer 挂 SDK 帧回调 +
  OpenCVCamera; 录制 = EpisodeRecorder + LeRobotWriter (lerobot16, 与旧数据集逐字段一致, 另写侧车
  `meta/realstack_episodes.jsonl`)。
  - 开录前读一次主从缓存: 关节差 > 5° (`collect.linkage_check_tol_deg`) 或读不到 → 拒绝开录 (固件联动可能关着)。
  - 录制中联动监视: 主从差连续 15 帧 > 15° → 跳帧 + 自动暂停。
  - **从臂夹爪读不到的帧不写** (`follower_gripper_missing`, 首次告警): 旧代码会静默用主臂夹爪顶替 = copycat。
- **有意改变的 teardown 行为 (spec §3)**: realstack 后端的"断开 / 关 UI"**不再调用 `robot.disconnect`** (旧代码会,
  臂会红灯), 只释放句柄; "重连" = 释放 + 重建 UI 侧实例 (嗅探器 / 相机 / 臂包装), 复用同一个从不关闭的 SDK 连接与
  它已初始化的夹爪句柄 (pyAgxArm 每个实例只许 init_effector 一次), 不对同一 USB-CAN 开第二个 SDK 实例。
- **拔插 USB-CAN 后的恢复需上机确认**: 我们不调 disconnect, 但 pyAgxArm 自己的 `robot.connect()` 在检测到通信错误时
  会**内部**调 `self.disconnect()` 再重建通信 (arm_driver_abstract.py:226-227, SDK 发起, 不是我们)。点"重连"能否恢复、
  恢复后夹爪句柄是否仍可读 (从臂夹爪读不到时录制会拒收帧并告警) 见 `realstack/docs/TUNING_ON_ROBOT.md` §6; 不行就重启 UI。
