# NERO 数据采集器用户手册

> 配套 `nero_data_ui` 主程序。覆盖采集 / 数据集管理 / 工具三大模块。
> 最近更新:2026-06-05

---

## 第一次使用

### 启动 UI

- 双击桌面图标,或命令行执行:
  ```bash
  python -m nero_data_ui.main
  # 或
  python nero_data_ui/main.py
  ```
- UI 默认最大化,左侧"采集"模块自动激活。
- 启动后会在 **后台尝试连接硬件**(USB-CAN + 双路相机),失败也不会阻塞,
  你可以继续浏览旧 dataset / 改 settings,等准备好再手动重连。

### 检查硬件

左下角 4 个控件:

| 控件 | 含义 |
|---|---|
| 🔌 连接 | 主动连一次硬件(已连接时禁用) |
| 🔁 重连 | 先断开再连(USB 偶发掉线时按这个) |
| ⏏ 断开 | 释放 USB-CAN + cam 句柄(关闭前推荐先按这个) |
| (状态) | 绿色 = 已连接,灰色 = 已断开,黄色 = 连接/探测中,红色 = 错误 |

状态栏右下 4 个圆点:

- 🟢 / 🟡 / 🔴 = OK / 警告 / 失败
- **CAN**:USB-CAN 链路 + leader/follower joint snapshot 新鲜度
- **腕部**:腕部相机帧新鲜度
- **高位**:第三视角相机帧新鲜度
- **主从**:主从最大关节偏差,> 5° 变红(打滑提示)

---

## 采集数据

### 快捷键(只在 "采集" 模块下生效)

| 键 | 作用 |
|---|---|
| `SPACE` | 开始 / 暂停录制(IDLE→RECORDING,RECORDING→PAUSED) |
| `S` | 保存当前 episode |
| `BackSpace` | 丢弃当前 episode |
| `ESC` | 关闭窗口(走完整 disconnect / closeEvent 守门) |

> 当焦点在某个按钮或弹窗上时,这些快捷键会被屏蔽,避免误触。

### 第一次按 SPACE

会弹两个对话框:

1. **选择 dataset 输出目录**(默认起始路径 `<项目目录>/nero_data/`,建议形如 `<项目目录>/nero_data/<任务名>_<日期>`,可用环境变量 `NERO_DATA_DIR` 改默认位置)。
2. **输入 task 描述**(英文短句,会被 LeRobot 用作训练时的 language label)。
   - 示例:`pick up the red block and place it in the box`
   - 不要写中文 / 表情,模型 tokenizer 一般只认英文。

之后录制就开始了。

### 录制流程

1. 按 `SPACE` 开始 → "● START" 按钮变红色 `● REC`,状态徽章 `● REC`。
2. 用示教器操作机械臂完成任务(典型 10–30 秒)。
3. 按 `S` 保存 → 按钮变蓝色 `💾 SAVING` → 保存完成后自动回 `IDLE`。
4. header 显示 `Saved: 1/30` 进度。
5. 重复直到录够目标数量(Settings 里改 `target_episodes`)。

### 录制中的反馈

UI 顶部两行 header + 进度条:

- 上行:`Task: xxx [● REC] ep#0 frames=300 actual=29.5Hz • last save: -`
- 下行:`Saved: 1/30 (3%) • This ep: 10.0s/15s`
- 4 像素细进度条:本条 episode 已采时长 / target_seconds;超时变红。

折叠详情面板(默认收起,Settings 可改默认展开):

- `Leader` 7 关节角(青色)+ gripper mm
- `Follow` 7 关节角(绿色)
- `Diff` 关节差(黄色),最大 > 5° 变红 → 表示主从打滑 / 卡阻

### 录制异常处理

| 异常 | UI 行为 |
|---|---|
| **相机卡帧 1 秒以上** | 自动 PAUSE,弹"保存 / 丢弃 / 等硬件恢复"三选项 |
| **CAN 断开 > 5 秒** | 自动 PAUSE,同上;状态栏 toast 提示重插 USB-CAN |
| **CAN 自行恢复** | 状态栏 toast 提示可按 SPACE 继续 |
| **主从偏差 > 5°** | 按 S 保存时弹确认对话框 |
| **episode 太短(< 3s)** | 若 Settings.`auto_discard_short` 开启 → 自动丢弃 + toast 提示 |
| **实测 fps 低于目标 15%** | 首次弹一次 dialog,之后每次低帧只 toast(避免刷屏) |
| **保存失败 (SAVE_FAILED)** | buffer 仍在内存;按 SAVE 重试,或 DISCARD 扔掉 |

---

## 数据集管理

### 数据集 → Browser

- 左侧列出当前 dataset 全部 episode:`🟢/🟡/🔴 alias 时长s`
- 选中后右侧 replay 视频 + 信息面板
- **✏ 改名**:给 episode 取友好名字(写到 `nero_meta/aliases.json`,
  不动 LeRobot 内部 ep_idx)
- **🗑 删除**:真删 parquet + mp4 + 重写 meta(episodes.jsonl / info.json /
  episodes_stats.jsonl 全部重排),后续 episode 会重 index。**无法 undo**。
  - 删完若已生成过 `stats.json`,必须重新 Finalize 才能训练。
  - 删除过程中 dataset 加 `.rewriting.lock`,中途 UI 崩了下次打开会拒载,
    手动处理 lock 文件后才能恢复。

### 数据集 → Stats

- 数字面板:总 episode / 总时长 / 总帧数 / 占盘
- 3 张直方图:duration / leader-follower diff mean / actual fps
- Issues breakdown:按类型(TOO_SHORT / LOW_FPS / HIGH_DIFF_MEAN ...)聚合,
  双击可跳到 Browser 对应 ep
- Task distribution:按 task 字符串分桶

---

## 工具

### 工具 → 设置 (Settings)

3 个折叠组。Apply 后写入 `nero_data_ui/config.json`。

**采集默认值**

| 字段 | 说明 |
|---|---|
| FPS default | 录制 fps,典型 30(DaBai DCW 物理上限) |
| Dataset dir | 当前录制输出目录(录制中无法修改) |
| Task description | 当前 task 描述(录制中无法修改) |
| Cam mapping file | 默认 `<项目目录>/nero_data/cam_mapping.json`,可用环境变量 `NERO_DATA_DIR` 改;启动时同步到 AppState |
| CAN channel | 通常 `0` |

**录制行为**

| 字段 | 说明 |
|---|---|
| Warn on low fps (< 25) | fps 低于目标 15% 弹 toast + 首次 dialog |
| Auto-discard short episode (< 3s) | < 3 秒的 episode 按 S 直接丢弃 |
| Target episodes | 进度提示用,不影响数据 |
| Target seconds per ep | 每条期望时长,进度条以此为满刻度 |

**界面**

| 字段 | 说明 |
|---|---|
| Theme | `dark` / `light`,Apply 立即生效 |
| Language | `zh` / `en`,Apply 后需**重启 UI 才生效** |
| Show details panel by default | LiveView 详情面板默认展开 |

> 改了 CAN channel / cam mapping file 会提示 **需要重启 UI**;
> theme / task / dataset / language(下次启动) / 录制行为则立即生效或下次启动生效。

### 工具 → 相机标定 (Cam Calib)

扫每个 cv2 cam idx 拍一帧预览,标记哪个是 `cam_wrist` / `cam_high`,
保存到 `cam_mapping.json`。

> **进 tab 前请先在 LiveView 停止录制**,标定会临时占用 cam。

### 工具 → 诊断 (Diagnostic)

- 实时监控 CAN bus / leader / follower / cam frame age(1Hz)
- 单独测 leader 关节、夹爪开合等

### 工具 → 维护 (Maintenance)

- **🔄 Refresh ep count**:刷新当前 dataset 的 episode 数
- **🔧 Finalize current dataset**:聚合 `meta/episodes_stats.jsonl` 写出
  `meta/stats.json`(训练 ACT / π0 等 policy 前**必须跑一次**,做归一化)
- **📂 Switch to another dataset**:切到别的 dataset 目录(底层走
  `AppState.set_dataset`,recorder._recorder 会被清掉,下次 SAVE 懒加载)

### 工具 → 导出 (Exporter)

- 把整个 dataset 打包成 zip / tar.gz(后台 QThread,不卡 UI)
- 默认输出到 `<项目>/nero_data/exports/<dataset 名>.zip`
- 用于传到训练机

### 工具 → 用户手册 (Help)

你正在看的这份文档。

---

## 关闭 UI

**永远用 ESC 或点 X**(closeEvent 会做完整 disconnect)。

> **不要用任务管理器强杀** — USB-CAN 句柄不释放,下次启动 connect fail,
> 需要拔插 USB-CAN 适配器才能恢复。

closeEvent 智能处理:

- **录制中关窗**(RECORDING / PAUSED)→ 弹"保存并退出 / 丢弃并退出 / 取消"
- **SAVING 中关窗** → 等保存完成(最多 30s,超时仍未完成会要求继续等)
- **SAVE_FAILED 中关窗** → 弹"重试 / 丢弃 / 取消"
- **有 ≥ 1 条 ep 的 dataset** → 弹"是否生成 stats.json"(可跳过)
- **硬件后台线程还在跑** → 状态栏提示等待,最多 10 秒后才真断开

---

## 常见问题

### USB-CAN 连不上

1. 检查 USB-CAN 适配器是否插好 + NERO 已上电
2. 拔 USB-CAN → 等 2 秒 → 插回
3. 点 🔁 重连
4. 还不行 → 重启 UI(不行就重启 PC,Windows candleLight 偶尔抽风)

启动时会跑子进程探测 USB-CAN 健康,失败的话状态栏会提示,
**不会因为 SDK 崩(0xC0000374)拖垮 UI**。

### 相机黑屏

1. 检查 USB cam 是否插好(USB 3.x 端口优先)
2. 是不是另开了一个 UI 实例抢占了 cam?(已有单实例锁防双开,
   但若上次没正常退出可能残留)
3. 进 工具 → 相机标定 看每路 cam 是不是真有信号
4. 如果 `cam_wrist` / `cam_high` 接反了,改
   `<项目目录>/nero_data/cam_mapping.json` 后重启 UI(或重跑相机标定)

### 实测 fps 显示低于 15%

可能原因:

- 真错:磁盘满 / dataset 在网络盘 → 换到本地 SSD
- 真错:CPU 满载(同时跑训练 / 浏览器吃满 CPU)
- 误报:某个 cam 物理 fps 不到 30 → 是物理限制,不致命

### Finalize 显示 episode=0

- 当前 dataset 路径下 `meta/info.json` 没找到或 `total_episodes=0`
- 检查 dataset_dir 是不是对的(Settings 或 Maintenance → Switch dataset)
- 或者数据真是空的(还没采过任何一条)

### Dataset 自动切换

如果 LeRobot 没法 resume 一个老 dataset(meta 损坏 / fps 不匹配等),
recorder 会自动 fallback 到一个加时间戳的新目录,弹对话框告知。
原 dataset 不会被改动,只是后续录制写到新目录。

---

## 数据格式 (LeRobot v2.1)

```
<dataset>/
├── meta/
│   ├── info.json              # fps, total_episodes, features schema
│   ├── episodes.jsonl         # 每行一条 ep 的 task 和 length
│   ├── episodes_stats.jsonl   # 每条 ep 的 stats(LeRobot 自动写)
│   ├── tasks.jsonl
│   └── stats.json             # 全局 stats(Maintenance.Finalize 写)
├── data/chunk-000/
│   └── episode_000000.parquet # state + action + timestamp
├── videos/chunk-000/
│   ├── observation.images.cam_wrist/episode_000000.mp4
│   └── observation.images.cam_high/episode_000000.mp4
└── nero_meta/
    └── aliases.json           # ep_idx → 友好名字(Browser 改名写这里)
```

**state / action 都是 16 维 float32**:

- `[0:7]` = follower joint angles (deg)
- `[7]` = leader gripper (mm)
- `[8:16]` = 0(预留双臂用,目前固定 0)

---

## 训练对接

录完 30 条后:

1. **工具 → 维护 → Finalize** 写 `stats.json`
2. **工具 → 导出** 打包 zip(可选,方便 scp 到训练机)
3. 数据传到训练机
4. LeRobot 训练入口(示例):
   ```bash
   python -m lerobot.scripts.train \
       --dataset.repo_id=local/xxx \
       --dataset.root=/path/to/dataset \
       --policy.type=act
   ```
5. 训练机视频解码:`torchcodec` 或给 `pyav` 打 patch
   (Windows torchvision 0.27 缺 `io.VideoReader`,Linux 一般 ok)。

---

## 故障上报 / 反馈

- 关键日志:UI 启动的终端会打印控制器内部的 print(很多 `[xxx]` 前缀)
- 进程崩溃时把终端输出 + dataset 路径 + 操作步骤一起发给开发
- `config.json` 在 `nero_data_ui/config.json`,出问题可备份后删,
  会按默认值重建

---

*Generated 2026-06-05.*
