# realstack — 真机分层框架 (Plan 1 底座 + Plan 2a 执行能力 + Plan 2b 数据/评测 + Plan 3 采集/飞轮)

上机调参 / 标定的唯一清单: `realstack/docs/TUNING_ON_ROBOT.md` (§7–§9 的新功能都默认关)。

设计文档: `docs/superpowers/specs/2026-11-09-realstack-layered-architecture-design.md`。
Plan 1 的目标 = 默认行为与旧 `experiments/agilex_route/client_b`(工作区版本)一致, 仅故障路径允许不同。
环境: `conda activate new_machine`(仍然需要, 只有它同时有 pyAgxArm + cv2); 测试解释器 `D:\anaconda\envs\new_machine\python.exe`。

## 1. 九层图与依赖规则

```
L9 config/      profile(pydantic, extra=forbid) + 点路径覆盖 + 快照      profiles/*.yaml, calib/*.yaml
L8 eval/        RunRecord(自描述运行目录) / LiveViz / legacy_export
L7 flywheel/    接管/rollout 导出(export.py, Plan 3)
L6 collect/     采集 EpisodeRecorder + 写盘器(lerobot16 / agilex_raw8, Plan 3)
L5 policy/      transport / executors / sources / arbiter / shapers / probe / loop(唯一控制循环)
L4 perception/  SensorHub 同步 + contracts(观测契约 agilex_b8, openpi_a32)
L3 safety/      SafetyChain(限位->限速) / SafetyState(RUNNING/HOLD/FAULT) / FaultCounter / Watchdog
L2 control/     运动后端(movej) + HomeMover
L1 hw/          ArmDriver(nero_sdk/fake/null/replay) / cameras(opencv/service/fake/replay, make_cameras) / HardwareSession
   core/        types(SI 单位) / units / clock / errors / events / registry
   apps/        cli(run/probe/home/recover/replay/collect/export/...) / run / ops / replay / collect / export_cli
```

依赖方向(`realstack/tests/test_layering.py` 强制):
`core` <- `config` <- `hw` <- {`control`, `perception`}; `safety` <- {`core`,`config`}; `eval` <- {`core`,`config`};
`policy` <- {`core`,`config`,`hw`,`control`,`safety`,`perception`}; `collect` <- {`core`,`config`,`hw`,`perception`}; `flywheel` <- 同上 + {`collect`,`eval`}(导出器用, 无环); `apps` 可依赖全部。
`realstack` 任何模块不得 import `vla` / `experiments` / `data_pipeline` / `nero_data_ui`(仅 `tests/legacy_ref/` 例外)。
`policy/loop.py` 只依赖 `core/events.py` 的协议(`TickLogger`, `Renderer`, `InterventionSource`); `build_loop`/`assemble_loop` 在 `apps/run.py`。

内部单位一律 SI: 关节 rad、夹爪开口 m、时间 s(`time.monotonic`); 图像 L1 之外为 RGB uint8。deg/mm 只出现在契约(模型空间)和 legacy 导出。

## 2. 逐层对标(每个模块 docstring 有 `对标:` / `差异:` 行; 出问题先拿对标实现的行为做参照)

| 层 / 模块 | 对标 | 沿用 | 主动差异 |
|---|---|---|---|
| L1 臂驱动 `hw/base.ArmDriver` | ros2_control `SystemInterface` + LeRobot `Robot` | 读写分离; connect/release 生命周期 | `release()` 不断 CAN(NERO disconnect 会红灯); 按运动接口分方法 |
| L1 相机 `hw/cameras` | LeRobot `cameras/opencv` | 后台抓帧线程, 主循环取最新帧 | 帧带 `t_capture`; 断线自重连 |
| L1 回放 `hw/replay` | LeRobot `replay` / ros2 bag play | 用录制数据驱动同一接口 | 以 traj npz + mp4 为源 |
| L2 运控 `control/` | ros2_control `controller_interface` + DROID/Polymetis | 后端可切换, 默认 forward position | 伺服环在电机驱动器内, 只送目标 |
| L3 安全 `safety/` | ros2_control `joint_limits` + libfranka 限速器 + ros `safety_limiter` | 位置限位 -> 限速链 | 夹爪不限速(旧代码实测必须直通); 状态机自研 |
| L4 感知 `perception/` | ROS `message_filters` ApproximateTime + UMI 延迟标定 | 带时间戳、取最近值 | 进程内实现; 契约 = openpi 输入 transforms 的客户端镜像 |
| L5 传输 `policy/transport` | openpi_client `WebsocketClientPolicy` | 原样包装 | 自动 NO_PROXY |
| L5 执行器 `policy/executors` | openpi `ActionChunkBroker` (sync) | horizon 语义 | 动作绑全局 tick; 请求/提交/取步三段式 |
| L5 循环 `policy/loop` | openpi `runtime.Runtime` + LeRobot `record_loop` | 定拍 | 多了 Arbiter/安全状态机/事件流 |
| L5 来源+仲裁 `sources`/`arbiter` | HG-DAgger 人工门控 + ros2 `twist_mux` | 优先级选择 | 混合过渡在 Plan 2 |
| L6 采集 `collect/` | LeRobot `LeRobotDataset` + AgileX raw | 逐字段对旧 nero_data_ui / record_b_raw | 侧车 + 拒帧计数 (§9.1) |
| L7 飞轮 `flywheel/` | HG-DAgger + pi*0.6 RECAP | 接管段 = 人工标签 | 三种动作约定 + manifest (§9.3) |
| L8 日志 `eval/` | LeRobot dataset + rerun; Kress-Gazit 2024 评测规范 | 一次运行一个目录 | 额外存 profile 快照 + git hash |
| L9 配置 `config/` | LeRobot draccus / Hydra | 类型化 + 点路径覆盖 | pydantic v2, 拼错键即报错 |

## 3. 出问题先看哪

运行产物在 `runs/<stamp>_<tag>/`(根目录由 `logging.root` 决定): `meta.json`(含 profile 快照 + git hash)、`events.jsonl`(逐条 flush)、`telemetry.npz`、`video.mp4`。
`telemetry.npz` 每拍字段: `state_*`(实测) -> `model_action`(模型原始) -> `target_*`(来源给出的目标) -> `safe_*`(过安全链后实际下发) + `source` / `chunk_id` / `chunk_index` / `infer_ms` / `loop_dt` / `safety_mode`; `safety_changes` 记录哪个过滤器改了值。

| 症状 | 先看 | 判断 |
|---|---|---|
| 下发值不对 | telemetry `target_*` vs `safe_*` vs 实测 `state_*` | target 就不对 -> L5(契约/执行器/模型); target 对 safe 不对 -> L3(`safety_changes` 看哪个过滤器); safe 对臂没到 -> L2/L1 |
| 臂不动 / 一直停 | `events.jsonl` 里 `safety_mode` 变化与故障事件; `safety_mode` 列 | HOLD/FAULT: 看是哪个 FaultCounter(arm/cam_*/write/arbiter)连续 3 次 |
| 启动卡住 | 启动序列事件(`probe`); 首次推理约 21 s 是 JIT, 正常 | 超过则看 server 是否 LISTEN(`ss -tlnp`) |
| 连不上 server | `policy/transport`; `policy/probe.check_server` 的报错 | 形状不符(`expect_action_dim`/`horizon`) -> profile 与 server 不匹配; 握手失败 -> 网络(NO_PROXY 已自动加) |
| 相机黑/卡/错位 | `realstack probe` 保存的帧; `hw/cameras/mapping.py`(nero_data/cam_mapping.json); 事件里 `cam_*` 故障 | index 会随插拔漂, 每次上机先 probe |
| 观测与旧版不同 | `perception/contracts/agilex_b8.py` + `tests/test_parity_obs.py` | 逐字段对旧 client_b |
| 限位/限速异常 | `calib/joint_limits.yaml`, `safety/filters.py`, `tests/test_parity_safety.py` | |
| 回 home 异常 | `control/home.py` 逐轴误差输出; `calib/safe_home.yaml` | 判真假看逐轴读数, 不看 TIMEOUT 回包 |
| 与旧行为对不上 | `realstack replay` + `legacy_export` | 见 §5 |

## 4. 扩展: 不改控制循环

各层注册表(`core/registry.Registry`, `@xxx_registry.register("名字")`, `create(name, /, **kw)`):
`arm_registry`/`camera_registry`/`gripper_registry`(`hw/base.py`), `motion_registry`(`control/base.py`), `contract_registry`(`perception/contracts/base.py`), `executor_registry`(`policy/executors/base.py`), `shaper_registry`(`policy/shapers.py`), `transport_registry`(`policy/transport.py`)。

通用步骤: 1) 写类(遵守对应 Protocol, docstring 写 `对标:`/`差异:`); 2) 加 `@registry.register("名字")` 并保证模块被 import(`apps/run.py` 顶部的 `import ... # noqa: F401` 是注册入口, 新模块照样加一行); 3) 在 profile yaml 里引用名字; 4) 补测试(有旧实现的写对齐测试)。

- 新观测契约: 按 `contracts/base.py` 的契约协议实现(`encode`/`decode`), 注册到 `contract_registry`, profile `policy.contract: <名>`, 必要时 `policy.expect_action_dim`。
- 新执行器: 实现 `ChunkExecutor`(`reset/wants_request/submit/step_for`), 注册到 `executor_registry`, profile `policy.executor: <名>`。
- 新后端: 运动后端注册到 `motion_registry`(profile `control.backend`); 新臂/相机/夹爪注册到 `arm_registry` 等(profile `hardware.arm`)。
- 新动作修饰: 注册到 `shaper_registry`, profile `policy.shapers: [名...]`(Plan 1 仅有注册表, 默认空)。
- 新目标来源: 实现 `TargetSource`(`name: Source`, `reset`, `next_target`)。目前**没有来源注册表**, 需在 `apps/run.assemble_loop` 里把它加进 `Arbiter({...})` 字典(循环本身不动); `Source` 枚举在 `core/types.py`。
- 新 profile: 复制 `profiles/ref.yaml`, 改 `name`/`policy.port`/`control.horizon`; 或命令行 `--set policy.port=9501 control.horizon=8`。

## 5. 新旧命令对照

| 旧 | 新 |
|---|---|
| `python -m experiments.agilex_route.client_b --host 127.0.0.1 --port 9229 --action-horizon 8 --live-viz --log-trajectory --traj-tag ref` | `python -m realstack run --profile bench_ref --live-viz --tag ref` |
| 6 月 ref 生产线(`client_b ... --port 9229 --action-horizon 10`; 注意工作区 client_b 的**默认** horizon 是 8 = `vla/protocol.ACTION_HORIZON`, 即 bench_ref) | `python -m realstack run --profile ref --tag ref`(`run` 不写 `--profile` 时默认就是 `ref`, horizon=10) |
| 七条 bench 腿(client_b 换 `--port`: 9501 pi05 / 9502 pi0 / 9503 oft / 9504 n15 / 9505 n17 / 9506 smolvla / 9507 act) | `--profile bench_pi05 / bench_pi0 / bench_oft / bench_n15 / bench_n17 / bench_smolvla / bench_act`(端口与 horizon=8 已写在 profile; 临时改用 `--set policy.port=X`) |
| `vla/_readonly_probe.py` | `python -m realstack probe --profile bench_ref`(不使能、不解抱闸、不动臂; 保存相机帧) |
| `python -m vla._recover` | `python -m realstack recover --profile bench_ref`(`--no-brake-release` 跳过解抱闸; 成败看逐轴误差) |
| (单独回 home) | `python -m realstack home --profile bench_ref` |
| client_b 无对应 | `python -m realstack run ... --dry-run`(NullArm, 仍连真相机与真 server) |
| `--log-trajectory` 的 `traj_<stamp>_<tag>.npz` + mp4 | 默认就写 `runs/<stamp>_<tag>/`(telemetry.npz + video.mp4 + events + meta); 导出旧格式: `python -c "from pathlib import Path; from realstack.eval.legacy_export import to_legacy_traj; print(to_legacy_traj(Path('runs/<目录>')))"` |
| 无 | `python -m realstack replay --traj <旧 npz> [--profile bench_ref]` 离线回放, 校验与旧版逐帧一致 |

其它: `--max-steps N` 限拍数; 停止运行只认终端 Ctrl+C(viz 窗口按 q / 关窗口**不会**停止, 启动横幅会提示)。
退出码: `run` 仅 status=ok 为 0, 其余非 0。status 取值: `ok` / `hold`(结束时停在 HOLD) / `fault`(运行中进过 FAULT, 即使后来 clear+resume) / `interrupted`(Ctrl+C, 含启动期) / `error`(异常); `meta.json` 另记 `final_safety_mode` 与 `worst_safety_mode`(R16); `replay` 最大误差 <1e-3 为 0, 超限 1, 缺旧代码源码(source checkout)为 2; `recover`/`home` 全部关节到位为 0 否则 1; `probe` 无硬失败为 0。bench_* 的 horizon 是 8(对应 `--action-horizon 8`), `ref` 是 10。
提醒: 1) `$env:NO_PROXY` 不再需要手设(transport 自动追加 host); 2) `conda activate new_machine` 仍然需要; 3) 每换端口/重启 server 首次推理约 21 s(JIT)是正常的, 别拍急停; 4) 一次只起一条腿(GPU)。

## 6. 真机验收清单(spec §7-4 + §9.1)

先做不碰机械臂的, 再上机; 急停在手。

1. **probe 只读体检**: `python -m realstack probe --profile bench_ref` — 7 个关节读数合理、相机 high/wrist 帧正确(没抢到内置摄像头)、未使能。(夹爪按设计不读, probe 会打印 "not read by design", 不是故障。)
2. **BRINGUP 各一次**(R9): `python -m realstack recover --profile bench_ref`(BRINGUP_RECOVER, 成败看逐轴误差到位, 七行 TIMEOUT 可忽略)与 `python -m realstack home --profile bench_ref`(BRINGUP_INFER, 严格硬失败; 优先用 home, 不必先起 server)各跑一次。
3. **与旧 client_b 对比**: 同一摆位各跑 1 轮 — 旧 `client_b ... --port 9229 --action-horizon 8 --log-trajectory --traj-tag ref` 与 `realstack run --profile bench_ref --tag ref`; 新跑用 `legacy_export.to_legacy_traj` 导出, 与旧 traj 对比(`state/raw/safe`)。
4. **拔一路相机看 HOLD**: 运行中拔 wrist(或 high)线, 连续 3 次失败后应进 HOLD 并在事件日志留痕, 不送零图像。
5. **拔网线看 policy_error -> HOLD**: 运行中断开到 server 的网络, 应出 `policy_error` 事件并进 HOLD: 臂停在**进入 HOLD 那一刻最后下发的目标**(冻结, 不跟随实测), 夹爪保持最后一次命令不松开; 结束 status=`hold`, 退出码 1。
6. **Linux socketcan**: 在 Linux 上 `python -m realstack probe --profile bench_ref --set hardware.can_interface=socketcan hardware.can_channel=can0`(pyAgxArm 在 Linux 用 interface=socketcan + channel=can0, Windows 默认 agx_cando + 0; `--set` 可重复也可一次跟多个 K=V, probe/home/recover/run 都支持)。**相机 index 必须显式给**: `nero_data/cam_mapping.json` 不进 git, Linux 上没有它会启动期硬失败; 用 `--set "hardware.cameras=[{name: high, index: 0}, {name: wrist, index: 1}]"`(index 以该机实际枚举为准, 先 probe 看帧), 或复制 `profiles/ref.yaml` 为本机 profile 在 `cameras` 里写 `index:`(显式 index 优先于映射文件)。

### 与旧 client_b 仅在故障路径上不同的行为(其余默认行为应一致)

- R8/R12: 模型输出含 NaN -> 契约 decode 抛 `ContractError` -> 整块 chunk 丢弃, 记 `policy_error`, 来源切 HOLD(保持最后下发目标, 见 R17), 下一拍重新请求(旧: 逐帧沿用上一命令)。NonFiniteHold 作为兜底保留。
- R9: `BRINGUP_RECOVER` 与旧 `_recover.py` 同样容忍(警告并继续, enable 重试); `BRINGUP_INFER` 启动期失败直接抛异常退出。
- R13: 看门狗是"先喂后查", 不会在首次推理 21 s JIT 时误 HOLD; 代价: 同步循环卡死不会被自动 HOLD(move_j 位置模式仍保持最后目标)。真正的停滞检测放 Plan 2 的流式后端。
- R14: 进入 FAULT 后循环继续记录/可视化, 但不再下发 move_j, 直到 max_steps 或 Ctrl+C。
  - **streaming / mit 后端例外 (控制环不再 set_target, 但发送线程还在跑)**: 目标在 FAULT 那一刻冻结, stale_s 后
    转陈旧保持 —— streaming 每周期重发最后一次实际发出的 q (anchor, dq=0); mit 每周期以 kp/kd 把臂阻抗保持在该
    anchor。目标不再变化, 所以是安全的 (等价于位置保持), 但臂**仍在被主动下发/保持**, 不是"不发命令"; 发送线程
    要到 run 结束 `motion.stop()` 才停。要彻底松开只能退出 run (或急停)。
- 相机永不送零图像: 抓帧失败沿用上一帧 + 计数, 连续 3 次进 HOLD。
- 启动期失败 = 抛异常退出(含 server 探针形状不对); 运行期瞬时故障 = 沿用上一值 + 计数, 连续 3 次(`safety.fault_hold_after`)-> HOLD。
- 额外: 启动先做一次探针推理(`policy/probe.py`), 21 s JIT 前移到启动期而不是 tick 0。
- R17: **HOLD = 冻结位姿**。进入 HOLD 时冻结目标 = 最后一次真正下发给运动后端的安全目标(关节) + 最后一次夹爪命令; 从没下发过才用首个实测位姿; HOLD 期间每拍重发同一目标, 不跟随实测(跟实测会蠕动、夹爪会松掉海绵); resume 后再次 HOLD 重新冻结。
- R16: 运行结束状态反映安全态(`fault` / `hold` 见 §5 退出码); HOLD 拍的 `infer_ms` 记 0(不沿用上一次推理耗时)。
- R18: 先连 server(建 websocket 客户端)再进 HardwareSession 使能臂(= 旧 client_b 顺序); server 不通时臂从未使能。
- R19: 回 home(不等)+ 探针之后、`loop.run` 之前再取一次新快照重设安全链基线(旧: 基线取在 move_cpv 刚发出时, 首拍限速会往回 home 前位姿拉); 事件日志记 `safety_baseline`。(这条正常路径也变了, 但严格更安全; 回放对齐不受影响, 30/30 仍过。)

## 7. Plan 2a: 执行能力 (全部默认关, 9 个旧 profile 行为不变)

需要上机才能确定的参数, 全部登记在 **`realstack/docs/TUNING_ON_ROBOT.md`** (唯一的上机清单)。
必填项缺了, 启动就 `ConfigError` 并指向该文件。

### 7.1 执行方式 (`policy.executor`)

| 执行器 | 行为 | 请求时机 | 参数 (`policy.executor_params.*`) |
|---|---|---|---|
| `sync` (默认) | = 旧 client_b / openpi ActionChunkBroker: 块用完再同拍推理。chunk 边界墙钟停 200–250 ms | 块尾 | 无 |
| `prefetch` | = 旧 `AsyncPrefetchBroker`: 块尾前 lead 步后台预取, 当前块用完后整段硬切。不丢过期步, 所以块内动作比 obs 晚约 lead 拍 | 剩 ≤ `prefetch_lead` (6) 步 | `prefetch_lead` |
| `blend` | 新块一到就接管: 按请求拍对齐, 丢掉在途期间已执行的过期步。交接后 `blend_steps` 拍线性加权, 夹爪默认不混合 | 剩 ≤ `blend_lead` (3, P2-R4) 步 | `blend_lead` / `blend_steps` / `blend_gripper` |
| `rtc` (桩) | 预取时把在途期间一定会执行的 d 步作为"承诺前缀"发给 server, 新块到达时校验前缀一致性。d 以控制拍计, 截到 [1, H//2]。**server 实现 inpainting 之前不要用** | 剩 ≤ `rtc_lead` (6) 步 | `rtc_delay_steps` / `rtc_lead` / `rtc_prefix_atol` |

非 sync 执行器都跑在单 worker 后台线程上 (`ThreadDispatcher`, 同时最多一个在途请求):

- `infer_timeout_s` = 2 s; 启动或 HOLD 恢复后的首个请求用 `first_infer_timeout_s` = 30 s, 给约 21 s 的 JIT 留余量。
- **饥饿拍不是故障** (P2-R3):
  - 预取在途且未超时、块还没到时, 保持冻结目标, 不计故障。telemetry 记 `source="starved"`, 块到达时发一次 `chunk_starved` 事件。
  - 没有在途请求、超时、或 worker 卡死, 才算故障, 走 FaultCounter → HOLD。
- `PolicySource.reset()` (resume / 交还时) **不取消在途请求**: 只把它标为作废, 结果到了丢弃。分发器同时只允许一个在途
  请求, 所以新请求要等旧请求回来才能发 —— reset 之后的保持 (starved) 最长约 **2 个推理往返** (旧的跑完 + 新的)。
  sync 执行器无此问题 (没有在途请求)。
- worker 卡死 (超过 2 × 超时) 后, 分发器**永久失效**: 之后一律 HOLD, 必须重开 run, 不会自动换线程重试。
  原因是 openpi websocket 在同一 socket 上并发会让回复错位。
- blend / rtc 在 H=8 下几乎是持续重规划, server 负载约为 1/延迟, 明显高于 prefetch。见 TUNING §3.3。

### 7.2 运控后端 (`control.backend`)

| 后端 | 行为 | 必填 |
|---|---|---|
| `movej` (默认) | = 旧行为: 每拍一次 `move_j` (位置模式, 伺服在驱动器内) | — |
| `streaming_js` | 控制环只推目标, 后台线程按 `rate_hz` 线性内插后发 `move_js` (不外推) | `control.streaming.rate_hz` |
| `mit` | 同一套线程/插值, 每步给 7 个关节发 `move_mit(p, v, kp, kd, t_ff)` | `control.mit.rate_hz` / `kp` / `kd` |

- 每次发送都按 `safety.max_joint_speed_rad_s / rate_hz` 逐关节钳在上次实际发出值附近, 这是最后一道限速 (`status()["clamped"]`)。
- **目标陈旧**: 超过 `stale_s` (默认 0.35 s) 没有新目标时, 停止插值, 重复最后发出的 q, 并报 `write` 故障 `stale_target`。
- **`write_faults` 按每次发送计数**: 100 Hz 下 `fault_hold_after=3` ≈ 30 ms 就 HOLD, 比 movej 敏感得多。
- MIT 增益限制比 SDK 更严: kp ∈ (0, 500], kd ∈ [0, 5]。
- 非 movej 后端启动时打印 WARNING。模式切换、SDK v_des 符号、stop() 之后臂的行为, 都要上机确认 (TUNING §4)。

### 7.3 动作插件 (`policy.shapers`, 按列表顺序串联, 每个看到的是上一个的输出)

| shaper | 行为 | 对标 |
|---|---|---|
| `gripper_latch` | 夹爪连续 3 拍 < 15 mm → 锁住该低值 3 s; 期间实测 < 8 mm 则提前释放 | 旧 `vla/safety.py` use_latch |
| `hover_force_close` | 张爪、静止持续 2 s → 强制闭爪; 若给了 `descend_target`, 先慢速下扎到目标再闭。目标超出关节限位时启动即 `ConfigError`; 下扎被卡住 15 拍会发 `descend_blocked`, 在到达的位置闭爪 | 旧 client_b force-close / descend |
| `intervention_bias` | 键盘偏置 j2/j4/j7 (每次按键 ±5°, 每拍最多 ramp 3°), 外加 force_close / force_open 覆盖夹爪 | 旧 client_b 按键干预 |

- 参数写在 `policy.shaper_params.<latch|hover_force_close|intervention_bias>`, 单位 SI。
  例外: `descend_target` 写 deg/mm 的 8 维列表。
- 事件只在状态转换时发 (`shaper/*`), 不逐拍发。
- 串联顺序有影响: 例如 latch 与 hover 同时开启时, 和旧代码不完全一致 (旧 client_b 从未同时开过)。
- **resume 语义** (P2-R2):
  - HOLD → resume 时保留操作员意图 (偏置目标、force_grip), 偏置从当前值继续 ramp。
  - latch 和 hover 的计时器、状态会被取消。
  - ⚠ 因此 **resume 可能把 shaper 闭上的爪重新张开** (模型若输出张开)。需要保持闭爪时 (诊断键位下) 先按 `c` 再按 `g`。

### 7.4 干预键位 (`--intervention` 或 `intervention.enabled: true`)

键盘读的是**控制台 stdin**, 不是 viz 窗口, 所以要让终端在前台。

**默认键位** (`intervention.preset: basic`, czj 2026-11-09 定: 平时只需要停 / 恢复):

| 键 | 动作 | 说明 |
|---|---|---|
| `h` / `g` | HOLD / resume | 循环直接处理 |
| `x` | clear (FAULT → 先 clear 再 g) | |
| `t` / `b` | 接管 / 交还 (DAgger, 见 §9.2) | 需 `teleop.enabled` + 主臂 |

**诊断键位** (`intervention.preset: diagnostic`, 即 profile `bench_ref_diag`; = 旧 client_b `--intervention` 的抓取干预键,
只用于诊断, 不用于采数据 / 评测), 在默认键位之外再加:

| 键 | 动作 | 需要的 shaper |
|---|---|---|
| `c` / `o` | force_close / force_open 夹爪 | `intervention_bias` |
| `j` / `k` | j7 偏置 −/+ | `intervention_bias` |
| `u` / `i` | j4 偏置 −/+ | `intervention_bias` |
| `n` / `m` | j2 偏置 −/+ | `intervention_bias` |
| `r` | 清偏置, 取消夹爪覆盖 | `intervention_bias` |

例: `python -m realstack run --profile bench_ref_diag`。显式给 `intervention.keymap` 时以它为准。

- HOLD 期间按键仍会更新意图。
- 键位大小写敏感: **Caps Lock 打开时所有键都会落空**, 且目前没有提示 (deferred)。
- stdin 不是 TTY 时只打印一次警告, 之后干预源永远为空。
- 已知: `close()` 之后再读会重新进入 cbreak (deferred)。

### 7.5 新 profile 对照表 (都以 `bench_ref` 为底: port 9229, horizon 8, agilex_b8; 各只改一项)

| profile | 相对 bench_ref 的唯一改动 | 能否直接跑 |
|---|---|---|
| `bench_ref_prefetch` | `policy.executor: prefetch` | 能 |
| `bench_ref_blend` | `policy.executor: blend` | 能 |
| `bench_ref_latch` | `policy.shapers: [gripper_latch]` | 能 |
| `bench_ref_diag` | 诊断键位 (`intervention.preset: diagnostic`) + `policy.shapers: [intervention_bias]` | 能 (只用于诊断) |
| `bench_ref_streaming` | `control.backend: streaming_js` | **不能**: 未填 `control.streaming.rate_hz`, 加载即 ConfigError (TUNING §4) |
| `bench_ref_mit` | `control.backend: mit` | **不能**: 未填 `control.mit.rate_hz/kp/kd`, 加载即 ConfigError (TUNING §4) |

临时试跑未标定的 profile, 用 `--set control.streaming.rate_hz=<实测值>`。旧 profile 快照的守卫见
`tests/test_profiles_plan2a.py`: 与 Plan 1 (3f3693e) 的快照逐字段比较, 新字段只能取默认值。

**关节限位透传** (`hardware.sdk_joint_limits_from_safety`, 默认 false):

- 开启时把 `safety.joint_limits_file` 的同一组数 (rad) 在 SDK create 时作为 `joint_limits=` 传入, 并打开 SDK 钳位。
  SDK 默认不开钳位, 出厂预设实际上不生效。
- 开启时要求 SAFE_HOME 落在限位内, 否则启动即 ConfigError。出厂表就不包含 SAFE_HOME (j2/j4/j7)。
- 所以要先按 `calib/joint_limits_measured.yaml.template` 实测限位 (TUNING §1)。

### 7.6 力矩监测 (`safety.torque`, 默认关)

- 每 `every_n` 拍读一次电机力矩, 按 |tau| 与阈值比较。事件边沿触发: `torque_exceed` / `torque_clear`。
- `mode=log` 只记录; `mode=hold` 超阈值即 HOLD。
- 阈值必须上机标定 (TUNING §2)。注意读数包含重力和摩擦; hold 模式有 re-HOLD 陷阱, 逃生方法是停掉 run 再 `recover`。

## 8. Plan 2b: 数据与评测

### 8.1 延迟标定

```
python -m realstack latency-probe --profile bench_ref --camera high --duration 20
python -m realstack latency-probe --profile bench_ref --camera wrist --duration 20
```

- 方法: 屏幕全屏显示单调时钟二维码, 相机拍屏, 解码出显示时刻, 与帧的 `t_capture` 相减。
- 结果按相机名合并写入 `calib/camera_latency.yaml`, 同时记录 index 和分辨率。运行时两者对不上就不使用 (相机 index 会漂)。
- 结果包含显示器刷新延迟 (约 8–16 ms), 是偏大估计。样本少于 30 时直接报错。
- 使用: profile 里写 `hardware.camera_latency_file: ../calib/camera_latency.yaml`。
  之后帧的估计采集时刻 = 驱动 `t_capture` − latency, 陈旧判断和 telemetry `stamp_cam_*` 都用它。
- **换相机、换分辨率都要重测** (TUNING §0)。

### 8.2 对齐检查

```
python -m realstack align-check runs/<stamp>_<tag>
```

读 `telemetry.npz` 的 `stamp_<流>` / `seq_<流>` 列, 报告以下几项。口径固定:

- **各流偏移** offset = t − stamp (ms, 正值表示数据比拍旧)。t 是拍开始时刻, 与 stamp 用同一单调时钟。
  - **arm 的 stamp 是读起始时刻** (snapshot 开始、调用 `arm.read()` 之前), 不含 CAN 读延迟。
  - `cam_<name>` 的 stamp 是帧 `t_capture` (有标定时再减去 latency)。
- **相机间差** = stamp_a − stamp_b。
- **帧间隔** = 控制环采到的新帧之间的间隔, 不是相机自身的帧周期。
- **图像陈旧率** = 相邻两拍 seq 相同 (同一帧被重复使用) 的拍数, 报 k/n 并带 Wilson 95% 区间。
  它**包含正常抖动 (30 Hz 相机配 30 Hz 环必然偶有重复), 不是故障率**。
  真正的故障看 `cam_*` FaultCounter (陈旧 > 0.5 s, 连续 3 次 → HOLD)。
- Plan 1 的旧运行没有 stamp 列, 会打印"不可用"并返回 0。

### 8.3 评测协议

```
python -m realstack eval new --name ab1 --profiles bench_ref,bench_ref_blend --positions p1,p2,p3,p4,p5 --trials 4 --seed 0
python -m realstack eval run runs/eval/ab1        # 逐次: 摆海绵 -> 回车 -> 跑 -> 判定 s / 1-7; q 退出, 下次接着跑
python -m realstack eval report runs/eval/ab1     # 打印并写 report.md / report.json
```

- **口径**:
  - 一律报原始计数 **k/n**, 加 **Wilson 95% 区间**, 不单报百分比。例如 `16/20 (80%, 95% CI 58–92%)`。
  - 两组比较用 Fisher 精确检验 (双侧)。依据是 Kress-Gazit et al. 2024 和 TRI LBM 的评测规范。
- **交错顺序**:
  - 每个摆位内按"块"交错: 每块 = 各 profile 的第 i 次试验, 块内随机洗牌。seed 固定时顺序可复现, 计划写在 `plan.json`。
  - 这样可以避免"先跑完 A 再跑 B"带来的时间漂移偏差 (电量、光照、海绵形变、server 热身)。
- **失败类型** (操作员在控制台按数字):

  | 键 | 类型 | 含义 |
  |---|---|---|
  | 1 | `misaligned` 未对准 | 下扎或闭爪时夹爪没有对准海绵 |
  | 2 | `closed_empty` 闭空 | 闭爪了, 但没夹到海绵 |
  | 3 | `dropped` 掉落 | 夹起后途中掉落, 或没放进桶 |
  | 4 | `collision` 碰撞 | 撞桌、撞桶, 或安全层 / 操作员因碰撞停止 |
  | 5 | `timeout` 超时 | 到 max_steps 或明显卡住不进展 |
  | 6 | `operator_stop` 人工停止 | 因安全或其他原因人工中止 (非碰撞) |
  | 7 | `other` 其他 | 其它情况, 在后面写注释 |

  `s` = 成功 (海绵进桶)。判定后面可以跟一段注释。结果逐行追加到 `results.jsonl`, 同时写进该次 RunRecord 的 `outcome.json`。
- **为什么每格 ≥ 4 次、每个 profile 合计 ≥ 20 次**:
  - 真机样本小, 区间很宽: 20 次里成功 16 次, 95% CI 仍是 **58–92%**; 10 次里成功 8 次是 49–94%; 4/4 也只能说明 ≥ 51%。
  - 少于 20 次时, 两个 profile 即使差 20 个百分点, 区间也大幅重叠。例如 16/20 对 12/20, Fisher p ≈ 0.30, 不显著。
  - 每格 (profile × 摆位) ≥ 4 次, 才能看出"某个摆位全挂"这类位置效应, 而不是把它平均掉。
  - 5 个摆位 × 4 次 = 20 次, 正好满足合计要求。
- 摆位: 评测前固定 5 个摆位并拍照存档 (TUNING §7)。
- 已知 (deferred):
  - run 启动就失败时仍会询问结果。操作员应按 `q` 跳过, 否则会污染 n。
  - `results()` 不按 key 去重, 不要手动重复追加。
  - 判定时按 q 丢弃的那次会留下孤儿 run 目录。

### 8.4 运行分析

```
python -m realstack analyze runs/<stamp>_<tag> [--csv out.csv] [--dt 0.0333]
python -m realstack analyze vla/runs/traj/traj_20260813_xxx.npz     # 旧 npz 也行, 缺列写 N/A
```

报告包含以下几节:

- **控制环时序**: dt 中位 / 均值 / p99、有效频率。
  - **冻结占比** = Σ dt (dt > 2 × 名义周期的那些拍) ÷ Σ dt (全部拍)。这是墙钟占比, 不是拍数占比。
  - 例: 08-13 ref 1230 帧, sync 下冻结占比约 43%。
  - 另报长拍里有多少落在 chunk 开头。
- **chunk 交接跳变**: 交接拍与其它拍的逐拍最大关节差 p50 / p99 (deg)。
- **关节漂移**: 每轴线性趋势 (deg/s) 和首尾差 (deg), j7 标为历史问题轴。
- **安全层触发**: 各过滤器改值的拍数。
- **来源时间线**: 各 source 的拍数。**饥饿拍单独记为 `source="starved"`**, 不并入 policy, 也不算故障。

`--csv` 输出逐拍派生量。已知 (deferred): 冻结占比的公式还没写进 docstring; `write_csv` 没有测试; loop_dt 回退到 t 差分时报告不提示。

## 9. Plan 3: 采集与数据飞轮

上机标定项 (主臂夹爪刻度、对齐容差、联动检查阈值、混合时长、两种模式能否混训等) 全部在 `TUNING_ON_ROBOT.md` §6 / §9。

### 9.1 采集 (两种模式)

```
python -m realstack collect --profile collect_linkage  [--dataset-dir X] [--tag T] [--set K=V ...]
python -m realstack collect --profile collect_software [--dataset-dir X] [--tag T] [--set K=V ...]
```

两种模式的 episode 格式相同: state = 从臂实测 (关节 + 从臂夹爪读数), action = 主臂原始读数 (ruling P3-R3, 夹爪**不乘**
`teleop.leader_gripper_scale`)。写盘器 `collect.writer` 默认 `lerobot16` (与旧 nero_data_ui 数据集逐字段一致, 另写侧车
`meta/realstack_episodes.jsonl`, 记 `collect_mode` / `leader_gripper_scale` / `skip_counts`), 也可选 `agilex_raw8`。
相对路径的 `dataset_dir` 按仓库根解析。

**键位** (与 record_b_raw 相同, 读控制台 stdin):

| 键 | 动作 |
|---|---|
| space | 开始 / 暂停 / 继续 |
| `s` | 保存, 进入下一条 |
| backspace | 丢弃当前条 |
| esc | **保存并退出** (不要的那条先 backspace; 0 帧的条直接丢弃; SAVE_FAILED 时第一次 esc 只警告, 第二次才放弃退出) |

Ctrl+C 退出时正在录的条**丢弃**, 不自动保存。保存 / 丢弃在后台线程做, 期间其它采集键只提示"进行中"。

**firmware_linkage** (`collect_linkage`, = 现做法 nero_data_ui / record_b_raw): 固件主从联动带动从臂, 软件**只读**。

- 只 `robot.connect()` + 读从臂夹爪 (`init_effector_once`), 不 enable / 不改联动 / 不下发 / 不 disconnect。
  主臂 (0x15X) 与从臂关节 (0x251-0x257) 都从 SDK 总线嗅探。
- **开录前联动检查**: 按 space 开录前连读 15 帧, 全部 max|主−从| > `collect.linkage_check_tol_deg` (5°) → 拒绝开录
  (联动看起来是关的: 跑过 software_teleop / `realstack run` 之后联动不会自动恢复)。nero_data_ui realstack 后端只读 1 帧 (不阻塞 UI)。
- **录制中联动监视 (LinkageWatch)**: 连续 `collect.linkage_watch_frames` (15) 帧主从差 > `collect.linkage_watch_tol_deg` (15°)
  → 这些帧跳过 (`linkage_diverged`) + 告警 + **自动暂停**。触发前已写入的最多 14 帧不回删, 看到告警就 backspace 丢弃。
- **从臂夹爪读不到的帧拒收** (`follower_gripper_missing`, 每条首次告警)。旧代码会静默用主臂夹爪顶替 = copycat 复发。
  正常采集 `skip_counts.follower_gripper_missing` 应为 0。

**software_teleop** (`collect_software`): BRINGUP_INFER (enable + **关固件联动**), 控制循环只有 TeleopSource,
主臂读数每拍经安全链 (限位 + 限速) 后 move_j 下发给从臂。

- **启动前对齐检查** (ruling P3-R2): 关节 `teleop.align_tol_deg` (5°) + 夹爪 `teleop.align_tol_gripper_mm` (10 mm)。
  超限打印最差关节与逐轴差, 拒绝启动 (退出码 3)。**从臂不会自动挪向主臂, 也不回 home**: 先手动把主臂摆到从臂附近。
- **只在 TELEOP 拍录帧**: 安全态 RUNNING 且来源 = teleop 才写; blend / hold / starved 拍都跳过 (`not_teleop`)。
- 另有干预键 `h` 停 / `g` 恢复 / `x` 清故障。**经过 h…g 的 episode 请丢弃**: HOLD 期间不录帧, 恢复后从臂经混合追上主臂,
  拼接处 state / action 都会跳变。
- **退出时控制台醒目提示"固件联动仍关闭"**: 回 firmware_linkage 采集前必须用 nero_data_ui 或厂家工具重开联动
  (开录前联动检查会拦住忘了开的情况)。
- RunRecord 照常写 (`meta.collect_mode = software_teleop`; 该 profile 默认不录视频)。

### 9.2 DAgger 接管

```
python -m realstack run --profile bench_ref_dagger --tag dag1 --live-viz
```

`bench_ref_dagger` = `bench_ref` + `intervention.enabled` + `teleop.enabled` + `hardware.leader.enabled` (其余逐字段相同, 有测试守卫)。

- `t` = 接管: 先做对齐检查 (同 9.1, 5° / 10 mm, 超限 `teleop_misaligned` 拒绝, `force` 可越过), 再用 `teleop.blend_s` (0.5 s)
  从策略目标混合到主臂; 接管期间不推理, 主臂读数经安全链转发。
- `b` = 交还: 策略源 reset, 在交还拍发新请求, 新 chunk 到了再混合 0.5 s 回到策略。
  - **`bench_ref_dagger` 用 `executor: sync`**: 新 chunk 在交还当拍同步算出, **没有**保持 / 饥饿拍, 也不报 `handback_waiting`
    (序列 policy → blend → teleop → blend → policy, 见 `tests/test_collect_app.py` 的 t50/b120 用例); 代价是交还当拍阻塞一次推理。
  - 只有非 sync 执行器 (prefetch / blend / rtc, 后台分发) 才有: 新 chunk 到之前**保持**混合起点目标 (source = `starved`,
    `handback_waiting` 只报一次; 冷启动首请求超时 30 s)。
  - 混合期间策略侧 shapers 生效 (接管前已叠上的 intervention_bias 偏置在第一拍一次回来,
  安全链限速兜底)。饥饿拍不推进混合权重, 也不会回退到更早的目标。
  - 交还拍对所有 shapers 调 `on_resume` (同 HOLD→resume, ruling P2-R2): 接管前触发的 hover 强制闭爪 / 进行中的下扎 /
    gripper_latch 锁存一律取消, 计数从 0 起, 不会在交还后复活。操作员意图保留 (只在诊断键位 `intervention.preset=diagnostic` 下才有这些键; 默认键位只有 h/g/x/t/b):
    **接管期间按的偏置键 / force_close|open 照样记下**, 交还后偏置从接管前的已叠值起按 3°/拍 ramp 到新目标; 不想要就在交还前按 `r` (reset_bias)。
  - 夹爪不混合 (P2-R4): 交还后第一个策略拍夹爪**立即**取策略值 —— 人刚抓住海绵、策略输出"张开"时会当场张爪。
- **快速跟手版 `bench_ref_dagger_fast`** (= `bench_ref_dagger` + control.hz 100 / streaming_js 200 Hz / speed_percent 100 /
  `policy.action_hz: 30`): 控制环 100 Hz (接管段跟手), 策略仍按 30 步/秒播放 (步间关节线性插值, 多 ≤1 步 ≈ 33 ms 延迟;
  `policy/rate.py`)。执行器 / horizon / lead / 故障计数仍按策略步; `teleop.blend_s` 按秒 (100 Hz 下 50 拍); 录像 30 fps;
  telemetry 逐 10 ms 拍并多 `extra_policy_step` / `extra_policy_alpha`; `realstack export` 自动重采样到 30 fps。
  上机验证项见 TUNING_ON_ROBOT.md §6 ②b。
- **dead dispatcher 保持 dead**: 交还不碰分发器。接管前 worker 已卡死 (永久失效) 的, 交还后策略拿不到目标 → 故障 → HOLD
  (`blend_aborted`), 与平时一样必须重开 run。
- HOLD 中按的 `t` / `b` 排队, 超过 `teleop.pending_ttl_s` (10 s) 才 resume 则作废 (`source_switch_expired`); 排队的切换丢掉 force。
  **接管中 HOLD 时排队的交还 (`b`) 过期后, resume 回到的仍是 teleop** (控制台打一行提示交还已作废): 想交还就 resume 后再按一次 `b`。
- telemetry 每拍 `source` 列 = `policy` / `blend` / `teleop` / `hold` / `starved`; `extra_leader_q` (T, 7) / `extra_leader_grip`
  = 主臂原始读数 (读不到的拍为 NaN), `stamp_leader` = 主臂读数时间戳。接管时实际下发命令看 `target_*` / `safe_*`, 不是 `extra_leader_*`。

### 9.3 导出 (三种动作约定)

```
python -m realstack export --runs runs/<a> runs/<b> --out <新目录> --format lerobot16|agilex_raw8 \
    --convention commanded_t|follower_t1|leader_t --segments teleop|all [--task ...] [--min-segment-frames 10] \
    [--cam-h 480 --cam-w 640] [--grip-open-mm X --grip-closed-mm Y] [--include-fault]
```

输入是 RunRecord 目录 (DAgger run 或普通 rollout); 输出目录必须不存在或为空 (不支持追加, 重新导整批即可)。
三种约定下 state 都 = 从臂 t 拍实测 (`state_q` / `state_grip`), 保持 copycat 修复; 区别只在 action 标签:

| `--convention` | action 标签 | `action_label` | 说明 |
|---|---|---|---|
| `commanded_t` (默认) | `safe_*` 列 (过安全链后实际下发) | `commanded_safe` | 接管期夹爪 = clip(scale × 主臂); FAULT 拍 safe 为 NaN, 剔除 |
| `follower_t1` | 同一段内下一拍从臂实测 `state[t+1]` | `follower_next` | = ref 的 next_qpos 约定; 每段**丢最后一帧**, 标签不跨段边界 / 缺视频 / 非有限值拍; `--segments teleop` 下 HOLD 本身就是段边界, 但 **`--segments all` 下 HOLD / starved 拍留在段内, 标签会跨过它们** (见下) |
| `leader_t` | 主臂原始读数 `extra_leader_*` | `leader_raw` | = 采集 / 旧 abs 约定; **只对 teleop 段有效** (P3-R4): `--segments all` + `leader_t` 直接拒绝; 旧 run 没有 `extra_leader_*` 列也拒绝 |

- `--segments teleop`: 只取 `source == teleop` 且 RUNNING 的拍 (blend / hold / starved / policy 都不要), 每段连续拍一个 episode;
  短于 `--min-segment-frames` 的段不导出, 记入 `manifest.skipped_segments`。
- `--segments all` (默认): 整条 run 一个 episode; FAULT 拍默认剔除 (`--include-fault` 保留), HOLD / starved 拍保留, 用侧车
  `safety_mode` / `source` 列自己过滤。**`follower_t1` + all**: HOLD / starved 拍的标签是"下一拍冻结位姿", 进出 HOLD 的拍标签会跨过
  冻结段 —— 训练前建议按侧车 `safety_mode == RUNNING` (必要时再排除 `source == starved`) 过滤帧。不可导出的拍 (缺视频 / 非有限值) 会把 run 拆成多段。
- **episode 语义** (ruling P3-R4): 每个 episode 带 `segment_kind` = `intervention` (teleop 段) | `rollout`, 以及
  `run_outcome` / `run_failure_type` / position / eval_session / trial (来自 2b 的 `outcome.json`; 没有该文件时只有 `outcome` = `unknown`, 其余字段为 None)。
  teleop 段的写盘器 outcome = `"intervention"` (人工纠正不背 run 的失败)。all 模式拆段时每段带 `part_index` / `n_parts` /
  `is_run_tail`, 只有尾段 `segment_terminal=true` 且 outcome = run 结果, 非尾段 outcome = `"non_terminal"`;
  尾段整段被写盘器拒收时 `manifest.inputs[].tail_dropped = true` (该 run 没有带终局结果的 episode)。
- **产物**: 数据集本体 + `realstack_sidecar.parquet` (逐帧 `episode_index, frame_index, run_dir, tick, t, source, safety_mode`;
  lerobot16 的 timestamp 是 frame_index/fps, 真实拍时间在这里) + `realstack_episodes.json` (逐 episode 元数据) + 写盘器自己的侧车 +
  `manifest.json` (最后写; **没有 manifest 的输出目录 = 导出失败, 手动删掉**)。manifest 记参数、每个输入 run 的 git hash /
  profile sha256 / 视频帧数与映射方式、`skipped_segments` / `dropped_ticks` / `rejected_frames`。
- **图像**: `image_source = run_video_mp4v`, 取自 RunRecord 的 `video.mp4` (左 high 右 wrist), **双重有损** (mp4v 录制 +
  lerobot16 再编 h264; 实测 mp4v 亮度约偏 −4 级)。帧 ↔ 拍对齐靠 `video_ticks.npy` (每写一帧记一个 tick, 原子写);
  旧 run 没有它就按相机 seq 列严格核对, 对不上报 ContractError, 不猜。
- **必须在 Linux 训练环境验证 `ds[0]`**: 本机 Windows env 的 lerobot 视频解码后端坏 (torchcodec DLL / VideoReader 缺失),
  测试只能回退 hf_dataset + av 解第 0 帧。scp 到 Linux 后先 `LeRobotDataset(repo_id, root=...)[0]` 看图像 / state / action 形状。
- 不同 `control.hz` 的 run 不能导进同一个 lerobot16 数据集 (fps 唯一); `--runs` 按路径去重。

### 9.4 UI 后端切换 (nero_data_ui)

nero_data_ui 可选两套硬件后端, 默认仍是旧路径 (legacy); 旧 exe `dist/nero_data_collector` 留作回退。

- **优先级 (ruling P3-R5)**: 环境变量 `NERO_UI_BACKEND=legacy|realstack` > **exe 身份** (新 exe 永远 realstack, 旧 exe 永远 legacy)
  > `~/.nero_data_ui/config.json` 的 `hardware_backend` (**只对源码运行 `python -m nero_data_ui` 生效**; Settings 里改, 重启生效)
  > `legacy`。exe 里该设置项只读。
- **新 exe**: `dist/nero_data_collector_realstack/nero_data_collector_realstack.exe`。**主工作区 `dist/` 里还没有它**
  (目前只有旧的 `dist/nero_data_collector/`; T8 只在其 worktree 里打过一次 round 0 的包, 不含 fix round 1)。
  上机前在仓库根打包: `PY -m PyInstaller nero_data_collector_realstack.spec --noconfirm` (约 7 min, 约 1.1 GB; TUNING §6 ⑤)。
- realstack 后端有两种采集模式 (Settings → Collect mode, 重启生效; config.json `collect_mode` / `collect_profile`):
  - **software_teleop (默认, 2026-11-10 起)** = 主臂单独 USB-CAN, 与 `realstack collect --profile collect_software_fast`
    共用 `apps/collect.py::SoftwareTeleopRig` (会话 BRINGUP_INFER + 通道自动识别 + 总线身份核对 + 慢速对齐 + 对齐检查 +
    控制循环 + TeleopGate)。连接 = **从臂使能并跟随主臂** (启动不自动连); 左下角 HOLD [H] / 恢复 [G] / 清故障 [X] 走控制循环的
    干预源 (= 控制台 h/g/x)。录制 = EpisodeRecorder (gate = TeleopGate, FollowerGripperGuard, fps = `collect.fps`),
    meta `collect_mode=software_teleop`。拒绝 (对齐差 > approach_max_deg / 主臂读不到 / 总线核对) 弹窗给原因。
    UI 的 CAN channel 只当从臂偏好 (扫描确认), 相机 index 用 UI 映射, RunRecord 写 `<DATA_ROOT>/realstack_runs/`。
    exe 打包需带 `realstack/profiles/*.yaml` + `realstack/calib/*.yaml` (spec 已加)。
  - **firmware_linkage** (旧共总线接线) = 只读采集 (同 9.1): 开录前读 1 帧做联动检查, 录制中 LinkageWatch → 自动暂停对话框,
    从臂夹爪读不到的帧拒收。详见 `nero_data_ui/README.md`。

### 9.5 teardown 策略变化 + 夹爪句柄复用

- **realstack 后端从不调 `robot.disconnect`** (UI 断开 / 关窗 / 重连都不调; 旧 nero_data_ui 会调)。原因: NERO 上
  disconnect 会让臂**红灯** (进故障态, 要走恢复流程)。只释放句柄: 先停嗅探器 (摘 SDK 帧回调) → 关相机 → `release()`。
- "重连" = 释放 + 重建 UI 侧实例 (嗅探器 / 相机 / 臂包装), **复用**同一个从不断开的 SDK robot, 不对同一 USB-CAN 开第二个 SDK 实例。
- **`init_effector_once`** (`hw/nero/sequences.py`): pyAgxArm 每个 robot 实例只许 `init_effector` 一次, 第二次抛错。
  重连时若再调就拿不到从臂夹爪 → 回退主臂夹爪 = copycat 复发。所以 BRINGUP_INFER / `prepare_motion` / `ReadOnlyNero.connect`
  都走它: 未初始化就调一次, 已初始化就复用 `robot._effector` (不是 AGX 夹爪则报错)。
- 拔插 USB-CAN: SDK 自己的 `robot.connect()` 遇通信错误会**内部**调 disconnect 再重建通信 (SDK 发起, 不是我们)。
  重连后夹爪句柄是否仍可读需上机确认 (TUNING §6)。
- **例外: 源码运行时的 `can_probe` 子进程** (旧代码, 未改): `main_window._hw_action("connect")` 在真连接前, **不分后端**都会起
  `python -m nero_data_ui.app.can_probe` 子进程; 它另建一个 SDK 实例 `robot.connect()` 后**调 `robot.disconnect()`**
  (`app/can_probe.py`)。冻结 exe 里 `_can_probe_subproc` 直接跳过 (`sys.frozen`), 所以**新 exe 不受影响**;
  源码运行 (`python -m nero_data_ui` + `NERO_UI_BACKEND=realstack` 或 config) 点"连接"时会跑。"重连"不跑 probe。
  这个 disconnect 是否会让臂红灯需上机确认 (TUNING §6 ⑤); 若红灯, 采集一律用 exe, 或改 probe (须单独决定)。

### 9.6 Plan 3 裁决汇总

| 编号 | 决定 |
|---|---|
| P3-R1 | 真机 parity = 同一批 CAN 帧新旧解码一致到 atol 1e-9 (deg / mm); 合成输入对旧代码仍逐字节; 从臂解码钉死 `mrad*0.001` (位精确) |
| P3-R2 | 接管 / 恢复对齐检查加夹爪 10 mm 容差 (force 可越过); `teleop.leader_gripper_scale` 默认 1.0, 上机标定; shapers 对 TELEOP / BLEND→TELEOP 直通; HOLD 中排队的切换丢 force, TTL 10 s |
| P3-R3 | 采集 episode 的 action = 录制线程读到的原始主臂读数 (= 旧约定 action=leader[t], 夹爪不乘 scale); meta 记 `leader_gripper_scale` + `collect_mode`; DAgger 导出要实际命令时取 `target_*` / `safe_*` 列 |
| P3-R4 | `leader_t` 只对 teleop 拍有效 (all + leader_t 拒绝); 导出 episode 带 `segment_kind` (intervention / rollout) + `run_outcome`; 接管段写盘器 outcome = `intervention`; all 模式带 `part_index` / `n_parts` / `is_run_tail` |
| P3-R5 | UI 后端优先级: env > 冻结 exe 身份 > config.json (仅源码运行) > legacy |

### 9.7 常驻相机服务 (`cam-service`)

Windows 上一个 USB 相机同一时刻只能被一个进程打开 (DirectShow 独占), 每次直连 open 约 3 s。常驻服务独占全部相机,
帧写进共享内存, 其他命令自动从它取 (open 毫秒级, 可多个程序同时用):

```
python -m realstack cam-service              # 默认 profile; 预览窗口: 左 high 右 wrist + 每相机 fps/seq/断连; q / ESC / 关窗口 / Ctrl+C 退出
python -m realstack cam-service --no-view    # 只跑服务
```

- 客户端 (run / collect / probe / latency-probe / nero_data_ui) 按 `hardware.camera_source`: `auto` (默认) = 每个相机都有活服务
  (共享内存段在 + 心跳 < 1 s) 就用服务, 一个都没有就直连 (= 旧行为), 只有一部分 -> 启动报错; `direct` / `service` 强制。
  启动时打印一行 `[cam] 相机来源: 服务 (pid N)` / `[cam] 相机来源: 直连 (...)`。
- 同一时刻只允许一个服务 (第二个直接退出, 退出码 2)。index 映射以**服务**的 profile 为准; 客户端 CameraCfg 的宽高与服务帧不同
  -> open 即 CameraError。
- 服务被关 / 被杀: 客户端 `disconnected=True`, read() 仍返回最后一帧 (t_capture 不前进 -> 感知层照常判陈旧 -> HOLD);
  重起服务后自动续上 (Windows: 接管同名段, seq 续接)。
- 实现: `hw/cameras/shm.py` (每相机 3 槽 + 写完再发布 + seqlock, 读者永远拿整帧) / `hw/cameras/service_cam.py` /
  `hw/cameras/factory.py` / `apps/cam_service.py`。

## 10. 后续

- **Plan 2a/2b 已落地** (§7–§8; 真机 A/B 未做, 参数见 TUNING_ON_ROBOT.md)。原规划: L5 动作修饰(latch/force-close/descend/gripper-tail/干预 bias ramp 移入)、AsyncExecutor/BlendExecutor/RtcExecutor 桩; L2 StreamingJSBackend/MitImpedanceBackend/TorqueMonitor; L4 LatencyProbe; L5/L7 TeleopSource、Arbiter 混合过渡、键盘干预、rollout 导出器; L8 EvalSession(k/n + Wilson CI)与分析器。
- **Plan 3 采集迁移已落地** (§9; 真机验收见 TUNING §6): L1 LeaderArm(被动嗅探移植)、L6 EpisodeRecorder + LeRobotWriter/AgilexRawWriter、两种采集模式(firmware_linkage / software_teleop)、`nero_data_ui` 改调 `realstack.hw` / `realstack.collect`(旧 exe 留作回退)。
- 切换默认入口(改 `docs/deploy_b_ref_runbook.md`)在真机验收通过之后。

## 11. 测试

`export REALSTACK_TRAJ_DIR=<repo>/vla/runs/traj; PY -m pytest realstack/tests -q`
真数据缺失时 parity 用例 skip(不设环境变量则默认 `<repo>/vla/runs/traj`); 合并后须在主工作区带真数据跑一次, 否则 parity 会静默跳过。
