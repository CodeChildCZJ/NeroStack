# NERO VLA 数据采集 Pipeline

Windows 10 上的 AgileX NERO 双臂主从遥操作数据采集器,直接输出 LeRobot v2.0 格式(mp4 + parquet),给 ACT / π0 / OpenVLA 训练用。

## 硬件配置

- **2 只 AgileX NERO 7DoF 机械臂**
  - Leader = 第二只,装枪型握把示教器(含电动夹爪)
  - Follower = 第一只,装电动夹爪
  - 固件级主从同步:7 关节 + 夹爪(通过 CAN 0x155-0x170 / 0x159 帧)
  - 共线 CAN 总线(两只臂 CAN_H/L 并联)
- **1 个 candleLight USB-CAN 适配器**(channel="0")
- **2 个 Orbbec DaBai DCW USB RGB 相机**(只用 RGB,640×480@30fps)
  - 腕部相机:装 follower 末端
  - 第三视角相机:固定高位俯视工作区

## 软件环境

- Windows 10
- conda 环境 `new_machine`(Python 3.10)
- 解释器路径:`D:\anaconda\envs\new_machine\python.exe`

### 一次性安装

```powershell
conda activate new_machine
pip install -r requirements.txt
# pyAgxArm 单独装(厂商 wheel)
```

## 目录结构

```
data_pipeline/
├── README.md                ← 你在看
├── requirements.txt
├── core/                    ← 核心采集器
│   ├── collect.py           ← 主入口
│   ├── can_streamer.py      ← CAN 后台 sniff (leader + follower)
│   ├── cam_streamer.py      ← 相机后台抓帧
│   └── recorder.py          ← LeRobotDataset 写盘
├── tools/                   ← 辅助工具
│   ├── setup_cam_mapping.py ← 相机标定 → cam_mapping.json
│   ├── audit_dataset.py     ← 数据集批量审查
│   └── replay_episode.py    ← 单 episode 视频 + 数值回放
└── debug/                   ← 故障排查脚本(只读)
    ├── sniff_quick.py       ← 3s 看 CAN 上哪些 ID 在飞
    ├── check_master_slave_sync.py  ← 15s 比 leader vs follower
    ├── can_diag.py          ← CAN bus state 诊断
    ├── verify_0x251_decode.py
    └── sniff_drag_test.py
```

## 标准使用流程

### 1. 第一次:相机标定(只跑一次)

```powershell
python data_pipeline\tools\setup_cam_mapping.py
```

每个相机会弹 cv2 窗口预览,按键:
- **W** = 腕部相机(wrist)
- **H** = 第三视角(high)
- **S** = 跳过(笔记本/不用)
- **Q** = 退出

结束后保存到 `<项目>/nero_data/cam_mapping.json`(可用环境变量 `NERO_DATA_DIR` 改默认位置,或 `--out` 指定)。**之后 collect.py 自动读这个文件,不用每次传 --cam_wrist/--cam_high**。

如果 USB 接线变了或 cam index 变了,重跑这个脚本。

### 2. 启动前自检(可选,推荐)

#### 2.1 sniff CAN 看主从是否在 broadcast

```powershell
python data_pipeline\debug\sniff_quick.py
```

期望看到:
- 0x155 / 0x156 / 0x157 / 0x170 ≈ 100Hz(leader 关节)
- 0x159 ≈ 100Hz(leader 夹爪)
- 0x251-0x257 ≈ 60Hz(follower 关节)
- 0x2A1-0x2A9(driver state)

**如果 0 帧 → 重插 USB-CAN 适配器**。

#### 2.2 dry-run(不开 cv2,只跑 5 秒打印健康度)

```powershell
python data_pipeline\core\collect.py --task "smoke" --dataset_dir "<项目>\nero_data\_unused" --dry_run
```

期望看到:
- `[ticks] 150 / 5.00s = 30.0 Hz`(主循环达标)
- 5 个源 staleness 0%
- `[MasterSlave] alive=True`

### 3. 正式采集

```powershell
python data_pipeline\core\collect.py `
  --task "pick the cube and place it in the box" `
  --dataset_dir "<项目>\nero_data\cube_to_box_v0" `
  --fps 30
```

**UI 键位**:
- **SPACE** = 开始 / 暂停(暂停后 frames 不归零,继续可累加同一 episode)
- **S** = 保存当前 episode 到 LeRobot 格式(后台编码 ~5 秒,期间 SPACE 被禁,UI 显示 "SAVING ep #N...")
- **BACKSPACE** = 丢弃当前 buffer(物理删除临时图像)
- **ESC** = 干净退出(注意:用 ESC 而不是窗口的 X 按钮,否则 CAN bus 不释放,下次启动会报错)

**typical 流程**:
1. 物体重新摆位 → 机械臂回 home
2. SPACE 开始
3. 拖示教器完成动作 8-15 秒
4. S 保存 → 等 UI "SAVING" 消失(~3-5 秒)
5. 重复

### 4. 数据审查

```powershell
python data_pipeline\tools\audit_dataset.py --dataset_dir "<项目>\nero_data\cube_to_box_v0"
```

输出每条 episode 的:时长 / 帧数 / 实测 fps / qpos-action 平均 diff / 异常标记。

异常自动标红:
- `LOW_FPS` < 25Hz(主循环卡过)
- `HIGH_DIFF_MEAN` > 10°(主从异常)
- `TOO_SHORT` < 3s 或 `TOO_LONG` > 60s
- `DT_SPIKE` > 100ms(单帧卡顿)
- `mp4 ≠ parquet` 帧数不一致

### 5. 单 episode 回放

```powershell
python data_pipeline\tools\replay_episode.py --dataset_dir "<项目>\nero_data\cube_to_box_v0" --episode 0
```

**键位**:
- **SPACE** = 暂停 / 继续
- **A / D** = 单帧后退/前进(暂停时)
- **+ / -** = 加速 / 减速
- **ESC / Q** = 退出

显示双相机拼图 + 每帧 qpos/action/gripper overlay。

## 数据格式

直接产 **LeRobot v2.0 dataset**,目录结构:

```
<dataset_dir>/
├── data/chunk-000/
│   └── episode_000000.parquet     ← state (16,) + action (16,) + timestamp
├── videos/chunk-000/
│   ├── observation.images.cam_wrist/episode_000000.mp4  ← libx264 CRF23
│   └── observation.images.cam_high/episode_000000.mp4
└── meta/
    ├── info.json                  ← features schema + fps + total_episodes
    ├── episodes.jsonl             ← 每 episode {idx, task, length}
    ├── episodes_stats.jsonl       ← 标准化用 mean/std
    └── tasks.jsonl                ← task_id ↔ 自然语言
```

### state/action 16 维布局

```
[0:7]  = follower 7 关节角度 (deg)
[7]    = leader 夹爪开度 (mm, 0~100)
[8:15] = 0 (左臂占位,未来双臂用)
[15]   = 0
```

**单臂模式** follower 占前 8 维,后 8 维全 0。换双臂时无需改格式。

### 单 episode 大小

- 30Hz × 15s × 2 cam × 480×640 + state/action
- ≈ **2-3 MB / episode**(libx264 CRF23 + parquet)
- 100 条 ≈ 250 MB,500 条 ≈ 1.2 GB

## 关键设计决策

1. **fps=30**(对齐 DaBai DCW 物理上限,业界 LeRobot SO-100 标准)
2. **单 CanStreamer**(同时 sniff leader + follower,避免 SDK reply 被偷)
3. **action = leader 当前关节**(主从遥操作 leader 实时广播,直接当 demo)
4. **qpos = follower 当前关节 + leader gripper**(follower 物理跟随 leader,夹爪因 SDK 在主从态下 get_status 返回 None,直接用 leader 0x159 解码值近似)
5. **直接写 LeRobot,不走 hdf5 中间格式**(省 100× 磁盘,免除 convert 工序)
6. **save 后台线程**(主循环 cv2 不卡死,saving 期间 UI 显示进度)

## 已知坑 / 注意事项

### A. CAN bus 没释放

如果 collect.py 没正常退出(比如点窗口 X 而不是 ESC,或者 Ctrl+C 时机不对),下次启动会报:

```
CanInitializationError: cando_open failed for channel 0
AgxCandoBus was not properly shut down
```

**解决**:
1. 检查残留 python 进程:`Get-Process python`
2. 杀掉:`Stop-Process -Id <PID> -Force`
3. 或者最简单 — **重插 USB-CAN 适配器**(物理拔插)

### B. 主从挂了

webui (192.168.31.1) 重新配置,EEPROM 持久化,断电不丢。

### C. opencv 必须 GUI 版

不要装 `opencv-python-headless`,否则 `cv2.imshow` 报 "not implemented"。
检查:`pip list | findstr opencv`,应该只有 `opencv-python`,没有 `headless`。

### D. lerobot 必须 pin 旧 commit

新版 lerobot 0.2+ API 变了(Robot 抽象 / dataset v3),我们代码不兼容。装 `requirements.txt` 里的 git pin commit。

### E. datasets < 3.0

新版 `datasets 3.x` 把 `__getitem__` 返回 Column 对象,旧 lerobot 用 list 接收会崩。

## 下游训练

数据集就是标准 LeRobot v2.0,直接被以下训练框架支持:
- **LeRobot 内置** ACT / Diffusion Policy(`lerobot-train --policy.type=act`)
- **openpi** π0(`scripts/train.py`,API 期望 LeRobot 格式)
- **OpenVLA**(需先转 RLDS)

**典型流程**:本地 Windows 采完 → scp 到 Linux GPU 服务器 → 训练。

## 故障排查

### 关节数值全 0

CAN sniff 没拿到帧:
- 跑 `debug/sniff_quick.py` 看总线情况
- 0 帧 → 重插 USB-CAN
- 有 0x155-0x170 但无 0x251-0x257 → follower 主控有问题
- 有 0x251-0x257 但无 0x155-0x170 → leader 没启动主从(webui 重设)

### follower 不跟随 leader

主从态丢了:
- `python data_pipeline\debug\check_master_slave_sync.py` 15 秒对比
- 如果 diff 很大,去 webui 重设主从配置

### actual_fps < 30

- 检查 CPU 占用是否有其他重负载进程
- 录制时关掉其他 cv2 窗口
- 确认 cam_streamer 显示 `fps_actual=30.0`(否则相机驱动问题)
