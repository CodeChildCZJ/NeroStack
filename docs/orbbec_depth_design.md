# Orbbec DaBai DCW 深度 + 内参采集 (realstack, 默认关)

分支 `feat/orbbec-depth` (基于 `0df8b10`)。状态: 设计 + 不需要硬件的部分已实现 (开关 `hardware.depth.enabled`,
默认 `false`)。2026-11-12 第一次上机后修了两个 bug + 对齐 / 内参的事实 (见 **0.1**, 以 0.1 为准; 下文旧描述已同步)。
下面的 `文件:行` 引用的是 `0df8b10` 的行号 (改之前的现状)。

## 0. 结论速览

| 问题 | 决定 |
|---|---|
| 后端 | 新相机后端 `orbbec_v1` (`realstack/hw/cameras/orbbec_cam.py`): 同一个 SDK pipeline 出 **彩色 + 深度 + 出厂内参 / 外参**; 默认 `align=none` = **原始深度 (深度传感器坐标系)**, 不是对齐到彩色 (DCW 硬件 D2C 只支持 16:9 彩色, 见 0.1); 按 **序列号** 找设备, 不按 OpenCV index; 这路相机 **OpenCV 不再打开** (DCW 彩色同一时刻只能一个消费者) |
| 深度帧率 (~5-10 fps) vs 30 fps 循环 | 深度是**独立的"最新帧"流** (自己的 seq / t_capture), 彩色到了立刻发布, **永不等深度**; 不默认开 `enable_frame_sync()` (可能把彩色拖到深度帧率) |
| 跨进程 | cam-service 每个深度相机多建一个共享内存段 `<前缀><名>__depth` ((H,W,1) uint16 mm) + 一个内参文件 `<前缀><名>__meta.json`; **彩色段布局一个字节都不变** |
| 落盘 | B 格式里加 `camera/depth/<cam>/<t_depth:.6f>.png` (16-bit PNG, mm, 0 = 无效; 默认原始深度, `config.json` 的 `aligned_to` 说明坐标系; 文件名规则同彩色, 用深度自己的采集时刻), 内参写 `camera/color/<cam>/config.json` (官方注释代码认的 `K` 键) + `camera/depth/<cam>/config.json` (深度 K / `T_color_depth`) |
| hdf5 | **不**走官方 `depth.names` (官方 data_sync 的"30 ms 内必须有 + 每帧只用一次"会把整条数据降到深度帧率); 官方转换不动, 之后跑 `python -m realstack.collect.depth_attach` 按彩色时间戳 hold-last 挂 `camera/depth/<cam>`、`camera/depthAge/<cam>`, 填 `camera/colorIntrinsic/<cam>` |
| 进程 / 环境 | **方案 A: cam-service 整个进程在 `orbbec_v1` 环境里跑**, 其他程序 (run / collect / UI) 照旧在 `new_machine` 环境从共享内存取帧, 不需要 SDK |
| 默认行为 | `hardware.depth.enabled=false`: 不 import pyorbbecsdk、不建深度段、不写任何深度文件, 侧车 / meta / 目录与之前逐字节相同 |

### 0.1 上机修正 (2026-11-12, 以这里为准)

**Bug 1 — 停流死锁。** 旧实现 `pipe.start(config, self._on_frameset)` 用 SDK 帧回调; open() 检查失败走
`_stop_pipeline()` -> `pipe.stop()` 永久卡死: pybind 的 `stop()` **持 GIL** 等 SDK 回调线程结束, 回调线程卡在我们的
Python 处理函数里等 GIL (faulthandler: 一个线程在 `depth_to_mm <- _handle <- _on_frameset`, 另一个在 `_stop_pipeline`;
绑定源码 `pipeline.cpp`: `wait_for_frames` 带 `gil_scoped_release`, `stop` 不带)。
修: **不用 SDK 回调**。`pipe.start(config)` + 自己的守护取帧线程循环 `pipe.wait_for_frames(100)` -> `_handle(frames)`,
停止事件结束循环; `_stop_pipeline()` 先置事件 + join 取帧线程 (<= 2 s), **然后**才 `pipe.stop()`。看门狗 / 首帧 /
设备时间戳去重语义不变。上机证据: 独立轮询脚本 (wait_for_frames(100) 循环后 pipe.stop()) 两台反复起停不卡。
单测: 假 SDK 记录 `stop()` 那一刻有没有线程还在 / 还会进 `wait_for_frames` (把顺序改回"先 stop 后 join"两个用例都会挂)。

**Bug 2 — 深度 profile 格式。** 旧实现要 `OBFormat.Y16`; DCW **没有 Y16**, 深度格式只有 **Y11 / Y12**。
上机 profile 表: 深度 640x480@30、1024x768@5/10、640x360@30、512x384、480x360、320x240 … (Y11/Y12; **没有 640x400**);
彩色 640x480@30 有 RGB / MJPG / NV12 / YUYV / BGRA, RGB 可用 (帧格式 RGB888)。
修: 深度格式依次试 Y11 -> Y12 -> Y16 (Y16 给别的型号); 不配尺寸 = **640x480**, 不配帧率 = **30**; 找不到 -> CameraError
列出试过的格式与 DCW 的 profile 表。彩色保持 640x480 RGB@30。

**对齐事实 (硬件 + Orbbec 文档)。** DCW 硬件 D2C **只支持 16:9 彩色 (640x360)**。彩色 640x480 时 SDK 只打一行
`Get supported D2C profile is null!`, 深度**没对齐**, 却照样出 640x480 —— 旧的"对齐后深度尺寸 == 彩色"检查会**误放行**。所以:

* `hardware.depth.align` 加 `none` 并设为**默认**: 不让 SDK 对齐 (`OBAlignMode.DISABLE`), 发布**原始深度** (深度传感器坐标系),
  meta `depth_aligned_to: "depth"`; open 不再做"深度尺寸 == 彩色"检查 (hw / sw 仍做)。
* `align=hw` + 彩色不是 16:9 -> open() **起流之前**就 CameraError (说明要 640x360 一类彩色, 否则用 none)。
* `sw` 保留, 未上机验证。

**内参 / 外参。** `pipe.get_camera_param()` 在 DCW 上是 **NaN** -> 改读出厂标定列表 `device.get_calibration_camera_param_list()`
(`CameraParamList.get_count()` / `get_camera_param(i)`; DCW 9 条; 每条 `rgb_intrinsic` / `depth_intrinsic` (fx fy cx cy width height)、
`rgb_distortion` / `depth_distortion`、`transform.rot` (3x3) / `transform.transform` (3, mm); 各条 RGB 内参相同, 640x360)。
fx<=0 或任一值非有限 / rot 不是旋转矩阵 -> 该条跳过。`camera_meta` (`orbbec_cam.calib_to_meta`):

| 键 | 含义 |
|---|---|
| `K`, `K_note` | 实际彩色流 (640x480) 的 3x3: 出厂 640x360 内参经**实测映射** `depth_register.DCW_640x480_IN_640x360` = (s 0.755, tx 77.8, ty 0.35) 换算 (`K_note` 以 `measured` 开头, 见 0.2); 彩色 16:9 时 = 出厂 RGB 内参 (同宽高比按比例缩放); 其他组合 None + 原因 |
| `color_K_native_16x9` (+ `color_intrinsic_native_16x9` / `color_distortion_native_16x9`) | 出厂 640x360 RGB 内参 + 畸变原样 |
| `depth_K`, `depth_K_note`, `depth_width` / `depth_height` | 发布出去的深度图的 3x3 与尺寸: align=none = 深度内参分辨率 == 运行中深度 profile 的那条 (`calib_index`); hw / sw = `K` |
| `depth_intrinsic` / `depth_distortion` | 选中那条的原始深度内参 / 畸变 |
| `T_color_depth`, `T_color_depth_note` | 4x4, `p_color = T @ p_depth`, **米** (SDK 平移是 mm, 已换算); 选中那条无效则用第一条有效的 |
| `calib_count`, `calib_entries` | 每条的 rgb / depth 分辨率与有效性 (上机排查用) |
| `depth_aligned_to` | `"depth"` (align=none) / `"color"` (hw / sw) |

写盘: `camera/depth/<cam>/config.json` 在 `aligned_to=depth` 时 `K` / `width` / `height` / `distortion` 换成深度自己的,
`frame=depth_optical`, 多 `T_color_depth`; `depth_attach` 的 `aligned_to` attr 与 `camera/depthIntrinsic/<cam>` 跟着
深度目录 config.json 走 (不再硬写 color)。彩色 `K` 为 None -> `colorIntrinsic` 保持官方空数组。

**仍是限制:** cam-service / `ServiceCamera` 的深度段仍要求深度尺寸 == 彩色尺寸 (默认 640x480 + 640x480 满足);
align=none 下配别的深度尺寸 (如 1024x768) 会在 cam-service 建深度段时 fail fast, 要放开得改 `cam_service._make_depth_writer`
和 `ServiceCamera._open_depth` 的尺寸检查。`hardware.depth.enabled=false` (默认) 时以上全部不生效。

### 0.2 开灯实测 (2026-11-12, 两台 DCW, 脚本 `%TEMP%/claude/orbbec_hwtest/lights/run_all.sh`)

| 项 | cam_high CHADB420053 | cam_wrist CH2SA33006E |
|---|---|---|
| 帧率 (开灯; 关灯时自动曝光压到 ~17) | 彩色 29.7 / 深度 29.7 | 29.7 / 29.7 |
| 深度有效像素 (640x480 原始) | 0.81 | 0.67 |
| 640x480 vs 640x360 彩色 (SIFT 相似变换) | s 0.7552, tx 77.98, ty 0.06, rms 0.41 px | s 0.7549, tx 77.65, ty 0.63, rms 0.38 px |
| 我们的配准 -> 640x360 vs SDK 硬件 D2C 深度 | 差值中位 2 mm, p90 9 mm | 2 mm / 4 mm |
| 配准到 640x480 后深度边缘 -> 彩色边缘距离 (中位 / 均值) | 0.95 / 1.46 px (不配准: 5.7 / 7.9 px) | 场景深度边缘太少, 不出数 |
| SDK 彩色 vs DSHOW 彩色 (同一时刻曝光略不同) | 平均逐像素差 3.2 | 2.5 |
| cam-service 两台都走 SDK (彩色 + 原始深度) | 启动 1.7 s, 停 1.2 s, 两路 29.8 fps | 同 |

结论: (1) 640x480 不是 16:9 的精确居中裁剪, 焦距比理想模型小 ~0.7%, 实测映射已写进 `K`;
(2) 出厂外参 / 内参用法正确 (与硬件 D2C 差 2 mm), 软件配准边缘误差 ~1 px; (3) 两台 DCW 时第二台枚举序列号为空,
`_find_device` 已改为按 index 建 device 再读序列号。待做: 手眼标定时用 ChArUco 直接标 640x480 彩色内参复核 `K`。

## 1. 现状数据流 (相机 -> 共享内存 -> 消费者 -> 盘)

```
DaBai DCW (UVC) --DSHOW--> OpenCVCamera 抓帧线程 --on_frame--> CameraService --ShmFrameWriter--> 共享内存 realstack_cam_<名>
                                                                                                     |
            run / collect / UI 进程: make_cameras(auto) -> ServiceCamera.read() <--ShmFrameReader------+
                                                              |
                                      EpisodeRecorder.tick() -> CollectFrame -> AgilexRawWriter -> episode_<i>/camera/color/cam_*/<ts>.jpg
                                                                                   |
                         官方 data_sync.py -> data_to_hdf5.py (camera/color/<cam> = 文件名数组, colorIntrinsic 空) -> hdf5_to_lerobot.py
```

* 抓帧: `realstack/hw/cameras/opencv_cam.py:36` `cv2.VideoCapture(index, CAP_DSHOW)`; 后台线程 `_loop` (`:172`),
  grab 成功时刻 = `t_capture` (`:192`, perf_counter 时基), BGR->RGB (`:195`), 每帧回调 `on_frame` (`:208`);
  index 来自 `CameraCfg.index` 或 `nero_data/cam_mapping.json` (`mapping.py`, 现在 `cam_high=0, cam_wrist=1`)。
* 服务: `realstack/apps/cam_service.py:49` 默认源 = OpenCVCamera; `_make_writer` (`:151`) 用首帧实际尺寸建段;
  回调直接写 (`:197-201`), 泵线程每 0.1 s 兜底轮询 + 心跳 + 断连标志 (`:207-228`); `ServiceLock` 保证一个前缀一个服务。
* 共享内存: `realstack/hw/cameras/shm.py` 每相机一个命名段, 头部 16 格 (`:55-56`, 最后一格原 `H_RESERVED` 恒 0),
  ≥3 槽轮转 + 每槽 seqlock, `write()` (`:242`) 只发布最新帧, `ShmFrameReader.read()` (`:359`) 永远交拷贝。
* 客户端: `realstack/hw/cameras/factory.py:34` `resolve_camera_source` (auto: 每个相机段都在且心跳 < 1 s -> 服务,
  一个都没有 -> 直连, 部分 -> CameraError), `make_cameras` (`:68-84`) 建 `ServiceCamera` / `OpenCVCamera`;
  `ServiceCamera.read()` (`service_cam.py:141`) 返回 `Stamped[Image]`, t_capture = 服务抓帧时刻。
* 采集: `realstack/apps/collect.py:404` 相机工厂, `:623` `build_writer`, `:705` / `:1029` 建 `EpisodeRecorder`
  (UI: `nero_data_ui/controllers/recorder_controller_realstack.py:264-268`, 同一个 `build_writer`);
  `EpisodeRecorder.tick` (`realstack/collect/recorder.py:245`) 读两路相机 (`:263`) + 主从臂, 判陈旧 / 重复,
  组 `CollectFrame` (`:300`) 交 `writer.add` (`:305`); B 格式写盘器 60 Hz 过采样轮询 (`auto_poll_hz`)。
* 落盘: `realstack/collect/writers/agilex_raw.py:85-91` `camera/color/<cam>/<ts:.6f>.jpg`, `ts` = 该帧 `t_capture`;
  侧车 `realstack_episodes.jsonl`。
* 转换 (官方, `third_party/data_tools/scripts`, gitignored): `data_sync.py` 只扫 `nero_data_params.yaml` 里列出的流
  (`depth.names: []`), 最近邻 + `--timeDiffLimit 0.03` + 每帧只用一次 (`del [:idx+1]`, `:466-469`);
  `data_to_hdf5.py:97-100` 建 `camera/color|colorIntrinsic|colorExtrinsic/<cam>`, 但读 `config.json` 的 K 的代码
  被注释掉 (`:155-160`) -> 内参 / 外参是空数组; `:161-188` 同样支持 `camera/depth/<cam>/*.png` (只是没启用)。
* 旧路径 `data_pipeline/core/{cam_streamer,collect,recorder}.py` (v8, 直写 LeRobot) 与 `experiments/agilex_route/record_b_raw.py`
  不在这次改动范围; realstack 不用 pyorbbecsdk, 只有没人用的 `scripts/vla_inference_python.py:16` 还 import 它。

## 2. 约束 / 事实

* DCW 深度 (USB PID 0659, OpenNI 协议) 只有 OrbbecSDK v1 / pyorbbecsdk 1.x 支持; `new_machine` 环境装的是
  `pyorbbecsdk2 2.1.1` (模块名同样叫 `pyorbbecsdk`, 两个版本**不能装进同一个环境**)。`orbbec_v1` 环境现状:
  Python 3.10.22, numpy 1.26.4, opencv-python 4.11.0.86, **pyorbbecsdk 1.3.1** (不是 1.3.4), 还没有 pydantic / PyYAML。
* DCW: 双目结构光, 0.2–2.5 m; 深度格式只有 Y11 / Y12 (640x480@30 等, 见 0.1); 硬件 D2C (`OBAlignMode.HW_MODE`)
  **只支持 16:9 彩色**; `pipeline.get_camera_param()` 是 NaN, 内参 / 外参读 `device.get_calibration_camera_param_list()`
  (每条 `rgb_intrinsic` / `depth_intrinsic` (fx fy cx cy width height), `rgb_distortion` / `depth_distortion` (k1..k6 p1 p2),
  `transform` (`rot` 3x3, 平移 = 属性 `transform`, mm))。对齐后深度用彩色内参; 原始深度用 `depth_K`。
* 彩色同一时刻只能一个消费者 (DSHOW 或 SDK)。cam-service 开着时 SDK 拿不到彩色, 反之亦然。
* 两个 USB-CAN 和两台相机在同一个 USB hub 上; USB 重新枚举曾把从臂 CAN 带断。
* 下游 HarnessVLA / RPent: 每步、与 RGB 同分辨率、对齐的度量深度 (float 米), 至少第三人称相机; `camera_meta`
  要 `intrinsic_K`; 之后要手眼外参 (cam_high: `T_base_cam`, wrist: `T_tcp_cam`)。

## 3. 设计

### 3.1 后端 `orbbec_v1` (`OrbbecV1Camera`)

* API 面按 pyorbbecsdk v1.3.4 examples (`depth_color_sync_align_viewer.py` / `multi_device.py` /
  `save_pointcloud_to_disk.py`) 与绑定源码核对过: `Context().query_devices()` ->
  `get_device_serial_number_by_index` / `get_device_by_serial_number` -> `Pipeline(device)`;
  `get_stream_profile_list(COLOR_SENSOR).get_video_stream_profile(w, h, fmt, fps)` (彩色依次试 RGB / MJPG / YUYV,
  与 `CameraCfg` 的 640x480@30 一致), 深度 `depth_width/height/fps` (不配 = 640x480@30; 只给一维时另一维传 0 = ANY),
  格式依次试 Y11 / Y12 / Y16; `Config.enable_stream` ×2 + `set_align_mode(DISABLE | HW_MODE | SW_MODE)`;
  `pipeline.start(config)` (**不传回调**) + 自己的取帧线程 `wait_for_frames(100)`; 内参
  `device.get_calibration_camera_param_list()` (见 0.1)。
* import 保护: 模块顶层不 import SDK; `open()` 时先读发行包元数据 (`importlib.metadata.packages_distributions`,
  不加载 DLL), 是 `pyorbbecsdk2` 或版本 ≥ 2 直接 `SdkUnavailable` (带"去 orbbec_v1 环境起 cam-service"的提示),
  否则才 `import pyorbbecsdk`。测试注入假 SDK (`sdk=`)。
* 取帧线程: 彩色帧 -> RGB uint8 立刻发布 (`on_frame`, 与 OpenCVCamera 同一回调签名, cam-service 不用改写帧路径);
  深度帧 -> `原始值 × get_depth_scale()` = uint16 mm, 单独发布 (`set_depth_callback`)。同一设备帧在多个 frameset
  里重复出现时按设备时间戳去重。
* 时间戳: 彩色 `t_capture` = 取帧线程拿到 frameset 的时刻 (perf_counter, 同 OpenCV 的 grab 时刻语义); 深度 `t_capture` =
  同一 frameset 彩色时刻 − (彩色设备时间戳 − 深度设备时间戳) (只用同一设备时钟的差值; |差| > 0.5 s 不信,
  退回收到时刻)。这样 recorder / 下游拿到的"深度比彩色旧多少"是对的。
* fail fast: `align=hw` 而彩色不是 16:9 (起流前)、找不到序列号 (报出 SDK 看到的全部序列号)、没有对应彩色 / 深度 profile、
  首帧彩色 3 s / 首帧深度 5 s 没来、hw / sw 时**对齐后深度尺寸 ≠ 彩色尺寸** (D2C 没生效: 不静默缩放) -> `CameraError`;
  失败路径的 `_stop_pipeline` 先 join 取帧线程再 `pipe.stop()`。
* 内参: `calib_to_meta` (见 0.1 的表); 同时记序列号、固件、profile、SDK 版本; `extrinsic: null` (手眼, 见 3.9)。
* 断连: 彩色 > 1 s 没来 -> `disconnected=True` (read() 返回最后一帧, 同 OpenCVCamera), 每 1 s 重建 pipeline。

### 3.2 帧率

彩色 30 fps 与深度 5-10 fps 各是一条"最新帧"。shm 里深度有自己的 seq / t_capture; recorder 每拍顺带读一次
"当时最新的深度", 深度缺 / 旧 (> `max_age_s`, 默认 0.3 s) 只计数 (`depth_counts`), **不跳过这一帧**;
写盘器按深度自己的时刻去重, 所以盘上深度文件数 ≈ 深度帧率 × 时长。`frame_sync` 默认关, 上机测开 / 关两种。

### 3.3 共享内存 / cam-service

* `shm.py`: 头部最后一格改名 `H_DTYPE` (0 = uint8, 1 = uint16), 旧段这格本来就是 0 -> **彩色段布局、大小、
  LAYOUT_VERSION 都不变**, 老客户端照读; `ShmFrameWriter/Reader(dtype=)`, 接管时也比较类型。
* 深度段 `<前缀><名>__depth`: (H,W,1) uint16 mm, 与彩色同 seqlock / 多槽 / 心跳 / closed 语义; 写者是深度回调
  (后端取帧线程) + 泵线程兜底轮询 + 心跳。现在要求深度尺寸 == 彩色尺寸 (见 0.1 "仍是限制")。
* 内参: 临时目录 `<前缀><名>__meta.json` (原子替换写), 带深度段 `instance`; 客户端只认 instance 对得上的
  (挡住上一个服务留下的旧文件), 服务退出时删掉。用文件而不是再加一个共享内存段: 静态数据、人能直接 `cat`。
* `cam_service.py`: 默认源对 `hardware.depth` 里的相机建 `OrbbecV1Camera`, 其余照旧 OpenCV; 开场白里深度相机
  打印序列号, 不查 OpenCV index; 预览状态栏多一个 `depth x fps`。

### 3.4 客户端

* `ServiceCamera`: 只有本进程 profile 也开了 `hardware.depth` 且本相机在列表里才 attach 深度段 + 读内参;
  服务没提供 -> `open()` 就 `CameraError` (要深度的采集不能悄悄录成没深度)。新方法 `read_depth()` ->
  `Stamped[DepthImage]`, `camera_meta()` -> dict | None。不开深度的客户端完全不碰深度段。
* `factory.make_cameras`: 直连 (`camera_source=direct`) 时深度相机建 `orbbec_v1`, 其余 `opencv`
  (只在 orbbec_v1 环境里能真打开; new_machine 里会 fail fast 并提示用 cam-service)。
* `core.types.DepthImage`: (H,W) uint16 mm, 只读; `meters()` -> float32 米 (下游要的度量深度, 无效 = 0)。

### 3.5 采集写盘 (B 格式)

```
episode_<i>/camera/color/cam_high/<t_color:.6f>.jpg     (不变)
episode_<i>/camera/color/cam_high/config.json            (新: K 9 个数行主序 / width / height / distortion / extrinsic=null / meta)
episode_<i>/camera/depth/cam_high/<t_depth:.6f>.png      (新: 16-bit PNG, uint16 mm, 0 = 无效, PNG 压缩级别 1; 默认原始深度)
episode_<i>/camera/depth/cam_high/config.json            (新: depth_unit=mm / depth_scale_m=0.001 / aligned_to=depth|color;
                                                          aligned_to=depth 时 K/width/height/distortion = 深度自己的 + T_color_depth)
```

* `AgilexRawWriter(depth_cams=("cam_high",))` (由 `build_writer` 按 `hardware.depth` 给; 只支持 agilex_raw8,
  lerobot16 + 深度 -> ConfigError); `EpisodeRecorder` 看 `writer.depth_cams` 决定读不读深度, 开录时把
  `camera_meta()` 交给 `writer.set_camera_meta()`; `CollectFrame` 多 `high_depth/wrist_depth` +
  stamps `cam_high_depth/cam_wrist_depth`。侧车多 `counts.cam_high_depth`、`meta.depth_counts`、
  `depth_write_errors` (都只在开深度时出现)。深度 PNG 写失败只计数, 不连累这一帧的彩色 / 关节。
* `config.json` 放在彩色目录里: 官方 data_sync 只扫 `.jpg` (没有才 `.png`), 不受影响; 官方 data_to_hdf5
  被注释掉的代码读的就是 `camera/color/<cam>/config.json` 的 `K`, 以后谁取消注释也能直接用。故意**不写**
  `parent_frame` (那段注释代码会把它变成外参矩阵, 全 0 会被当成"单位阵外参")。

### 3.6 hdf5 (`realstack/collect/depth_attach.py`)

官方 `data_sync` 对每个同步帧要求每路流在 30 ms 内都有数据且每帧只用一次 -> 把深度列进 `depth.names`
会把整条 episode 降到深度帧率 (彩色 / 关节丢 2/3)。所以:

1. `nero_data_params.yaml` 的 `depth.names` 保持 `[]`, 官方 `data_sync` -> `data_to_hdf5` 不变 (结果逐字节不变);
2. 再跑 `python -m realstack.collect.depth_attach --raw <B 目录> [--max-age 0.3]`, 对每个同步后的彩色帧取
   `t_depth <= t_color + 5 ms` 的最近一帧深度 (hold-last, 因果, 与推理时"只能拿到最新深度"一致), 太旧 -> 空:
   * `camera/depth/<cam>`: 相对文件名 (与 `camera/color/<cam>` 同 dtype, 无深度 = ""), attrs `unit=mm, aligned_to=<深度 config.json 的 aligned_to>, pairing=hold_last`
   * `camera/depthAge/<cam>`: float32 秒 (NaN = 无)
   * `camera/colorIntrinsic/<cam>`: 彩色 config.json 的 3x3 K (None 时保持空数组); `camera/depthIntrinsic/<cam>`: 对齐到彩色 = 同一个 K,
     原始深度 = 深度 config.json 的 K
   * `camera/colorExtrinsic/<cam>`: 只有 config.json 里 `extrinsic` 是 4x4 时才写; 未标定保持官方的空数组
   幂等 (重跑先删同名数据集)。`hdf5_to_lerobot.py` 只读 `camera/color/<cam>`, 不受影响。
3. 建议之后把第 2 步接到 `experiments/agilex_route/run_b_convert.py` 的 data_to_hdf5 之后 (这次没改)。

### 3.7 开关 (`hardware.depth`, `realstack/config/schema.py::DepthCfg`)

```yaml
hardware:
  depth:
    enabled: false          # 总开关; false = 旧行为逐字节相同
    cameras: [high]         # 这几路改由 SDK 出彩色+深度 (OpenCV 不再开)
    serials: {high: CHADB420053}   # 待核对: 哪个序列号是 high (见 6.1)
    align: none             # none (默认, 原始深度) | hw (只支持 16:9 彩色) | sw (未验证)
    depth_width: null       # null = 640x480; 格式依次试 Y11 / Y12 / Y16
    depth_height: null
    depth_fps: null         # null = 30 (1024x768 只有 5 / 10)
    frame_sync: false
    max_age_s: 0.3          # recorder: 深度比 now 旧超过这个就不写
```

`--set hardware.depth.enabled=true hardware.depth.serials.high=CHADB420053` 可用 (loader 支持嵌套 dict)。
开了必须给序列号且相机名存在、序列号不重复, 否则加载即 ConfigError。cam-service 和所有客户端要用**同一组**
`hardware.depth.*` (客户端据此决定要不要 attach 深度)。
注: `profile_snapshot` (RunRecord 的配置快照) 会多出 `hardware.depth` 这一节 (默认值); 数据文件不受影响。

### 3.8 进程 / 环境: 选方案 A

**A (选定): `cam-service` 整个进程跑在 `orbbec_v1` 环境里。**

```
D:\anaconda\envs\orbbec_v1\python.exe -m realstack cam-service --set hardware.depth.enabled=true hardware.depth.serials.high=<序列号>
# 其他程序照旧 (new_machine), 同样的 --set:
D:\anaconda\envs\new_machine\python.exe -m realstack collect ... --set hardware.depth.enabled=true hardware.depth.serials.high=<序列号>
```

理由:
1. 环境的分界正好落在已有的进程边界上: 只有 cam-service 碰设备, 客户端只读共享内存, 不需要 SDK —
   new_machine 不用动 (也动不了: pyorbbecsdk2 与 v1 同名模块冲突)。
2. 一个进程独占全部相机, 沿用 ServiceLock / 心跳 / 接管 / 预览, 一个前缀一个服务的不变量不破。
3. 深度相机的彩色必须由 SDK 出, 所以所谓"单独的 depth-service"其实要连这路彩色一起服务 = 第二个相机服务,
   要拆 ServiceLock、两个进程同时枚举同一个 hub 上的 USB (正是带断 CAN 的那类操作), 收益为零。
4. 两个环境都是 Python 3.10 + numpy 1.26.4, perf_counter 跨进程同一时基 (shm.py 的前提) 成立。

代价 / 要做的: `orbbec_v1` 里补 `pydantic==2.13.4`、`PyYAML==6.0.3` (与 new_machine 同版本; cam-service 的 import
闭包只要 numpy / opencv / pydantic / yaml); 不深度的那路 (wrist) 在服务里用的是 orbbec_v1 的 opencv 4.11
(new_machine 是 4.13), DSHOW 行为要上机确认, 不行就把 orbbec_v1 的 opencv 钉到 4.13。

B (不选): 另起一个只管深度相机的 depth-service 进程 —— 理由见上第 3 条。

### 3.9 下游 (HarnessVLA / RPent) 与外参占位

* 每步深度: hdf5 `camera/depth/cam_high[i]` -> `cv2.imread(..., IMREAD_UNCHANGED)` (uint16 mm) × 0.001 = float32 米;
  `camera/depthAge/cam_high[i]` 是这张深度比彩色旧多少秒。**默认 align=none: 深度在深度传感器坐标系, 不与彩色同像素网格**,
  下游要用 `depthIntrinsic` (= `depth_K`) 反投影 + `T_color_depth` 变到彩色系, 再用彩色 K 投影 (彩色 640x480 的 K 待核对, 见 0.1)。
* `camera_meta`: `intrinsic_K` = `camera/colorIntrinsic/cam_high` (3x3, 现在 640x480 时为空), 分辨率 = config.json `width/height`。
* 外参占位: 现在 `extrinsic: null` / hdf5 `colorExtrinsic` 空数组 = "未标定"。手眼标定后建议存
  `realstack/calib/hand_eye.yaml` (`high: {T_base_cam: 4x4, 单位 m}`, `wrist: {T_tcp_cam: 4x4}`), 由 cam-service 合进
  meta 的 `extrinsic`, 写盘器 / depth_attach 自动带到 config.json / `colorExtrinsic`。wrist 每帧的 `T_base_cam`
  = FK(q) · `T_tcp_cam`, 由下游用 puppet 关节算, 不在采集时存。
* 推理时 (realstack run) 把深度 / camera_meta 接进 obs 还没做 (ServiceCamera 已有 `read_depth()` / `camera_meta()`)。

## 4. 环境 / 文档要改的行 (2026-11-12 已按下表改, 型号统一为 DaBai DCW)

| 位置 | 现在 | 应改为 |
|---|---|---|
| `environment.yml:61-62` | `# ── 相机 SDK(可选,Orbbec 深度相机用)` / `- pyorbbecsdk2` | realstack 不用它 (RGB 走 OpenCV DSHOW); 注明"仅旧脚本 scripts/vla_inference_python.py 用; DCW 深度要 pyorbbecsdk 1.x, 在单独的 orbbec_v1 环境, 两者同名模块不能共存", 或干脆删掉 |
| `README.md:3` | `NERO 机械臂 + Orbbec G330 相机` | `NERO + 2 台 Orbbec DaBai DCW (cam_high 第三人称 / cam_wrist)` |
| `项目说明.md:10` | `Orbbec G330 深度相机` | DaBai DCW ×2 |
| `项目说明.md:19` | `Orbbec Gemini 330 (G330) / RGB-D，深度对齐到彩色帧` | DaBai DCW; RGB 640x480@30 (DSHOW); 深度 Y11 640x480@30 (默认不对齐; 硬件 D2C 只支持 16:9 彩色), 只有 SDK v1 |
| `项目说明.md:22` | `pyorbbecsdk（Python） + OrbbecSDK_ROS2` | RGB: OpenCV DSHOW + cam-service; 深度: pyorbbecsdk 1.x (orbbec_v1 环境) |
| `项目说明.md:66` | `含 G330 OrbbecViewer 52 页手册` | 注明是 G330 的, 不是我们这台 |
| `docs/03_data_collection.md:12` | `Depth … 30 Hz` | DCW ~5-10 Hz (实测后填), 独立流 |
| `docs/03_data_collection.md:28` | `[G330 相机]` | `[DaBai DCW]` |
| `docs/03_data_collection.md:71-72` | `Depth 640×480 16bit @ 30fps … 20 GB` / `uint16 PNG 2-5 GB` | 按实测深度帧率重算 |
| `docs/03_data_collection.md:89` | `相机内参 G330 出厂自带, 读 /camera/color/camera_info` | 出厂标定列表 `device.get_calibration_camera_param_list()` 经 cam-service 写 `camera/color/<cam>/config.json` |
| `docs/04_vla_integration.md:13-15` | `G330 相机 / pyorbbecsdk / 30Hz RGB+D` | DCW / OpenCV + cam-service / RGB 30 Hz + D ~5-10 Hz |
| `docs/02_first_day_checklist.md:3,13,95` | `Orbbec G330` / `装 G330 相机` (Linux udev) | DaBai DCW; Windows 下深度要 OrbbecSDK v1 |
| `docs/00_reading_guide.md:3,50-51,113-114` | G330 / G330 OrbbecViewer / `refs/repos/pyorbbecsdk/examples/depth_viewer.py` | DCW; 例子指向 pyorbbecsdk v1.3.4 examples |
| `configs/README.md:7` | `camera_g330.yaml` | 该文件不存在, 删这一行 |
| `scripts/vla_inference_python.py:16-18` | `from pyorbbecsdk import …` | 标注为废弃模板 (没人用) |

## 5. 硬件测试计划 (相机空闲时做)

**安全前置 (必须按顺序):** 1) 臂回 home (`python -m realstack home`); 2) 停掉所有 realstack 进程 (UI / collect /
run / cam-service, 包括常驻的 cam-service); 3) 然后才能装驱动或开 SDK。两个 USB-CAN 和两台相机在同一个 hub,
USB 重新枚举曾带断从臂 CAN。**做完后**: 重新核对 `nero_data/cam_mapping.json` (现在 `cam_high=0, cam_wrist=1`,
重新枚举后可能互换: 用 `latency-probe` / 预览挡镜头确认) 和 CAN (`python -m realstack probe`), 再恢复 cam-service。

1. 驱动 / 枚举 (orbbec_v1): 列设备 PID / 序列号 / 固件; 挡镜头确认 **哪个序列号是 cam_high**。
2. profile 盘点: 每台的彩色 (格式 / 640x480@30 有无 RGB) 与深度 profile (分辨率 / fps), 默认深度 fps。
3. 单相机 SDK 直连 (orbbec_v1 里 `--set hardware.camera_source=direct`): 彩色是否稳 30 fps; 深度 fps (Y11 640x480@30);
   `get_depth_scale()`; meta 的 `calib_entries` / `depth_K` / `T_color_depth`; 起停多次不卡 (Bug 1 回归)。
   (已知: get_camera_param() 是 NaN; 640x480 彩色下 HW D2C 不生效, 见 0.1。)
4. 彩色一致性 (关键): 同一场景 SDK 彩色 vs DSHOW 彩色: 镜像 / 翻转、视场、曝光 / 白平衡、像素均值差。
   已有策略是用 DSHOW 图训的, SDK 彩色若明显不同就要决定是否接受分布偏移 (见 6.3)。
5. `frame_sync` 开 / 关: 彩色会不会被拖到深度帧率; 深度 / 彩色设备时间戳差 (= 深度比彩色旧多少)。
6. 混合: high 走 SDK、wrist 走 DSHOW 同时开: 都能开? wrist 的 DSHOW index 变不变? SDK Context 会不会占 wrist?
7. cam-service (orbbec_v1, 深度开) + new_machine 客户端: UI 预览 / collect 正常; `ServiceCamera.read_depth()` 有数;
   `latency-probe` 重测 cam_high 彩色延迟 (SDK 路径与 DSHOW 不同, 要更新 `realstack/calib/camera_latency.yaml`)。
8. 深度质量: 平面墙 0.3 / 0.5 / 1.0 / 1.5 m 实测 vs 卷尺, 空洞比例; 工作台实际距离下的空洞 / 边缘。
9. 短 episode (B 格式, 深度开): 深度文件帧率、PNG 大小 / 磁盘吞吐、`overrun_ticks` 与不开深度对比;
   跑官方 data_sync + data_to_hdf5 (应与不开深度时一致) + `depth_attach`, 看 `with_depth` 比例和 `depthAge` 分布。
10. 反投影: 原始深度 + `depth_K` -> 点云, `T_color_depth` 变到彩色系, 用 `color_K_native_16x9` 投到 640x360
    (或 640x480 的候选 K: 16:9 水平裁剪) 叠 RGB, 看边缘 -> 定 640x480 彩色的 `K`; 再试 640x360 彩色 + `align=hw` 对比。
11. 恢复: 停 orbbec_v1 的 cam-service, 起回 new_machine 的 cam-service (深度关), 行为与之前一致; 再核对映射和 CAN。
（拔插相机的断连测试先不做: 同 hub 上有 CAN, 风险大; 要做就断开 CAN / 臂断电。）

## 6. 未决问题 (2026-11-12 开灯实测后更新)

已解决:
1. ~~序列号对应~~: `CHADB420053` = cam_high (DSHOW idx0), `CH2SA33006E` = cam_wrist (idx1)。
3. ~~SDK 彩色 vs DSHOW 分布差~~: 同一时刻平均逐像素差 2.5-3.2 (曝光时刻不同), 视为同一路输出。
4. ~~orbbec_v1 依赖~~: 已装 pydantic 2.13.4 / PyYAML 6.0.3, cam-service 在该环境跑通。
7. ~~磁盘~~: 深度 PNG 实测 40-55 KB/帧 × 30 fps ≈ 1.6 MB/s/相机, 不用改压缩。
9. ~~USB 带宽~~: 两台都 SDK 彩色+深度 30 fps (USB2.0 链路) 稳定。
10. ~~对齐路线~~: 640x480 彩色 + 原始深度, 下游用 `depth_register` 软件配准 (见 0.2)。

仍未决:
2. 腕部要不要深度? 实测有效像素 0.67 (近处 < 0.2 m 无效), 两台都开已验证可行, 用不用看 RPent。
5. RPent 约定: 无效深度用 0 还是 NaN; 是否截到 2.5 m; 可接受的深度年龄 (现默认 0.3 s); 配准在线做还是离线做。
6. 手眼标定: 等 ChArUco 标定板 (建议 6x8, 25 mm); 结果文件与单位 (建议 3.9 的 hand_eye.yaml, 米); 顺便直接标 640x480 彩色内参复核 `K`。
8. LeRobot: 要不要把深度也带进 hdf5_to_lerobot (官方深度代码也是注释掉的)? 现在只到 hdf5。

## 7. 已实现 (默认关, 无硬件单测 `realstack/tests/test_orbbec_depth.py`, 35 个)

* `realstack/hw/cameras/orbbec_cam.py` (新): `OrbbecV1Camera` (注册名 `orbbec_v1`, 取帧线程轮询 `wait_for_frames`) + 纯函数
  (颜色 / 深度转换、时间戳、K 缩放、出厂标定列表 -> meta `calib_to_meta`)
* `realstack/hw/cameras/shm.py`: `H_DTYPE` / `dtype=` / 深度段名 / 内参文件读写
* `realstack/hw/cameras/service_cam.py`: `read_depth()` / `camera_meta()` / 深度段 attach
* `realstack/hw/cameras/factory.py`, `__init__.py`: 直连时深度相机走 `orbbec_v1`
* `realstack/apps/cam_service.py`: 深度源 / 深度段 / 内参文件 / 预览深度 fps / 开场白打印序列号
* `realstack/config/schema.py`: `DepthCfg`, `HardwareCfg.depth`, `depth_enabled_for()`
* `realstack/core/types.py`: `DepthImage`
* `realstack/hw/fake/camera.py`: `FakeDepthCamera` (注册名 `fake_depth`)
* `realstack/collect/{base,recorder}.py`, `writers/agilex_raw.py`, `apps/collect.py`: 深度进 CollectFrame / 落 PNG / config.json
* `realstack/collect/depth_attach.py` (新): hdf5 事后挂深度 + 内参

没做: 推理 obs 接深度、lerobot16 深度、手眼外参文件、`run_b_convert.py` 接 depth_attach、第 4 节的文档修正。
