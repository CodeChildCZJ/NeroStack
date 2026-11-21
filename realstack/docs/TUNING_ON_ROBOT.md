# realstack 上机调参清单 (TUNING_ON_ROBOT)

这是**唯一的**上机清单。凡是"需要真机才能定"的参数, 代码里都不给猜测的默认值: 必填项缺了, 启动时直接
`ConfigError`, 报错信息会指向本文件。新功能默认全关, 9 个旧 profile 的行为不变。

每项按同一格式写: **怎么测 / 判据 / 填到哪个配置键**。配置键用点路径写, 可以写进 profile yaml, 也可以临时用
`--set 键=值` 覆盖 (`python -m realstack run --profile X --set a.b=1 c.d=2`)。

通用前提: `conda activate new_machine`; 急停在手; 每次上机先跑 `python -m realstack probe --profile bench_ref`
(相机 index 会随插拔漂, 每次都要看帧); 一次只起一条 server 腿; 每换端口, 首推约 21 s 是 JIT, 不是死机。

建议顺序 (前面的项是后面的前提):
0 相机延迟 → 1 关节限位 → 2 力矩阈值 (log 模式) → 3 预取 / 混合执行器 → 4 流式 / MIT 后端 → 5 RTC (等 server)
→ 6 主臂 / 采集 → 7 评测前准备。

---

## 0. 相机延迟实测 (Plan 2b)

每台相机测一次。**换相机、换 USB 口导致 index 变化、或换分辨率, 都要重测**。标定文件里记录了 index 和分辨率,
运行时两者对不上就不使用该条标定 (会打警告)。

- **怎么测**: 把显示器摆到相机视野里, 然后
  `python -m realstack latency-probe --profile bench_ref --camera high --duration 20`, wrist 再跑一遍。
  屏幕会全屏显示单调时钟二维码, 相机拍屏, 解码出"显示时刻", 用它和帧时间戳相减。
  - 结果按相机名合并写入 `realstack/calib/camera_latency.yaml` (`--out` 可改路径)。
  - 有效样本不足 30 个时直接 `ConfigError`, 不给统计量。
- **判据**:
  - n ≥ 30。
  - p90 − median 小于约 1 帧 (33 ms)。差得更多说明曝光、USB 带宽或屏幕刷新不稳, 先排查再用。
  - 两台相机的 median 差会直接进入多流对齐 (见 README "对齐检查")。
  - 结果包含显示器刷新延迟 (60 Hz 屏约 8–16 ms), 是**偏大**的估计。
- **配置键**: `hardware.camera_latency_file: ../calib/camera_latency.yaml` (默认 None = 不扣延迟)。
  开启后, 帧的估计采集时刻 = 驱动 `t_capture` − latency, 陈旧判断和 telemetry `stamp_cam_*` 都用这个值。
- 已知限制: 标定文件记的是 profile 里的 width/height, 不是设备实际交付的分辨率。驱动若悄悄降分辨率, 需要人工核对。

## 1. 关节限位 (安全层 + SDK 透传)

**现状**: `calib/joint_limits.yaml` 等于 SDK 出厂预设 (`pyAgxArm ROBOT_JOINT_LIMIT_PRESET["nero"]` 的 deg 版)。
controller 统计了 08-13 的 30 条录制, 结论是这张表偏紧:

- 原始策略动作有 **12% 的帧**超出这张表: j4 2664 帧、j7 2121 帧、j2 914 帧。其中 1024 帧在前 60 帧, 即离开 home 时。
- 实测 state 本身到过 j4 125.9° / j7 95.9° / j2 −100.5°。
- **SAFE_HOME 自己就在表外**: j2 −100.485 (表 ±100)、j4 125.909 (表 hi 123)、j7 95.913 (表 ±90)。
- 后果:
  - 安全链 `JointLimitClip` 会把这些帧截到表边上。
  - `hover_force_close` 的 descend_target 若照抄 home 姿态, 启动即 `ConfigError`。
- 保守的过渡值建议: j4 hi 128 / j7 ±98 / j2 ±103。**只有上机确认机械余量之后才能用**。

**SDK 侧事实** (pyAgxArm 源码, `api/agx_arm_factory.py:96-115`, `nero/default/driver.py:139-170`):

- `create_agx_arm_config(joint_limits={"joint1": [lo, hi], ...})` 在 create 时可以覆盖预设 (单位 rad)。
- 但 SDK 的软限位**默认是关的** (`_joint_limits_enabled = False`)。关着时 move_j/move_js 只夹到 ±2π, MIT 的 p_des 只夹到
  ±12.5 rad, 出厂预设实际上不生效。
- 要让 SDK 按表钳位, 必须调 `set_joint_limits_enabled(True)`。
- 旧代码 `vla/nero_env.py:419` 的注释写"move_j 内部 clamp 到 SDK joint_limits", 这个说法不成立: 旧栈从没开过 SDK 钳位。

**realstack 的透传开关** (`hardware.sdk_joint_limits_from_safety`, 默认 false):

- 开启 = 把 `safety.joint_limits_file` 的**同一组数** (换成 rad) 在 create 时传给 SDK, 并立即
  `set_joint_limits_enabled(True)`。这样 SDK 钳位与安全层一致, 成为第二道防线, 安全层和 SDK 不会各用一张表。
- 开启时会检查 SAFE_HOME 是否在表内, 不在就启动 `ConfigError`。否则 SDK 会把回 home 夹在限位上。
  所以**用出厂表时无法开启**, 必须先实测。
- probe / recover / home / run 四条路径都走这个开关。

- **怎么测**:
  1. 复制 `realstack/calib/joint_limits_measured.yaml.template` 为 `joint_limits_measured.yaml`。
  2. 臂失能 (拖动) 状态, 打开 `nero_data_ui`, 看 "Follow J1..J7 (deg)" 读数。
  3. 每个关节、每个方向各拖一次, 慢慢拖到机械极限 (感到硬止挡或控制器报限位就停, 不要硬怼), 记下读数。
  4. 往回收 2–3° 余量, 填进表 (lo = 读数 + 余量, hi = 读数 − 余量)。未实测的关节保持出厂值。
  5. 先只改 `safety.joint_limits_file`, SDK 透传保持关, 跑 `python -m realstack recover` / `home` / 一次 bench_ref。
  6. 再打开透传, 重复第 5 步。
- **判据**:
  - SAFE_HOME 在表内 (开透传时由启动检查强制)。
  - 回 home 逐轴误差 < 1° (`home` 命令的输出)。
  - 新表下跑一轮, `telemetry.npz` 里 `safety_changes` 中 limit 过滤器的触发帧占比明显低于 12%。
    `python -m realstack analyze <run_dir>` 的"安全触发"一节有计数。
  - 全程无碰撞、无控制器限位报错。
  - 开透传后 SDK 不再打印 `Warning: joints[i] = ... must be within`。打印了说明安全层和 SDK 的表不一致。
- **配置键**:
  - `safety.joint_limits_file: ../calib/joint_limits_measured.yaml`
  - `hardware.sdk_joint_limits_from_safety: true` (可选, 建议在实测表稳定后再开)
- **逃生**: 开着透传且表把 SAFE_HOME 排除在外时, 连 `recover` 也会拒绝启动 → 加 `--set hardware.sdk_joint_limits_from_safety=false` 再跑。
- **SDK 钳位是静默的**: 越限时 SDK 只 `print("Warning: joints[i] ...")` 然后照样夹住, 从不抛错, 不进 FaultCounter,
  不算故障。唯一的检测手段就是看控制台有没有这条 Warning (上面的判据)。
- 注意: 换了限位表, 安全链行为就变了。旧的 30 条回放 parity 只对出厂表成立, 这是预期内的。

## 2. 力矩阈值 (safety.torque)

力矩监测默认关。开启 (`safety.torque.enabled=true`) 时 `thresholds_nm` 必填, 没有默认值。

- **怎么测** (一定先用 log 模式):
  1. 用 `--set safety.torque.enabled=true safety.torque.mode=log "safety.torque.thresholds_nm=[999,999,999,999,999,999,999]"`
     跑**正常抓取 3 轮**。阈值故意给大, 只为让它采数。
     - 当前 `torque_exceed` / `torque_clear` 只在越线时发事件, 不逐拍落盘。
     - 要拿逐拍力矩, 得另写脚本 (`arm.read_motor_torques()` 按 every_n 采) 或临时把阈值降低, 用 `torque_clear` 事件的 `peaks` 反推。
  2. 对每个关节取 3 轮 |tau| 的 p99, 再 × 1.5 作为阈值。
  3. **按姿态分别看**: 读数是 SDK 原始电机力矩, **包含重力和摩擦**, 没有扣除动力学模型 (NERO 没有官方可用模型)。
     同一关节在 home、下扎、抬起时的静态力矩可能差很多。
     - 若某关节在不同姿态下的 p99 差异大, 阈值取最大姿态的 p99 × 1.5。
     - 宁可松一点也别紧。太紧会在正常姿态下误触发。
  4. 用 log 模式和新阈值再跑 3 轮。判据通过后才考虑 `mode=hold`。
- **判据**: log 模式 3 轮正常抓取, `torque_exceed` 事件数 = 0。人为轻推臂 (或让夹爪顶桌面) 时能看到 `torque_exceed`。
- **配置键**: `safety.torque.thresholds_nm` (7 个 N·m, 按 |tau| 比), `safety.torque.every_n` (默认 3, 即每 3 拍读一次),
  `safety.torque.mode` (`log` | `hold`)。
- ⚠ **re-HOLD 陷阱** (hold 模式):
  - resume 时监测器 `reset()` 会清掉越线状态, 若该关节仍超阈值, 下一个读拍立刻再次 HOLD。
  - 阈值标得不准、或在某个静态姿态下重力力矩本身就超阈值时, 就会出现"按 g 恢复 → 立刻又 HOLD"的死循环。
  - **逃生**: 停掉这次 run (Ctrl+C), 再 `python -m realstack recover --profile <同一个>` 回 home。然后回到 log 模式重新标定。
- ⚠ **无新鲜度检查**:
  - `pyAgxArm get_motor_states(i)` 返回的是最后一帧缓存的反馈。CAN 卡住后, 旧帧看起来和有效读数一样。
  - 监测器会看到"冻住"的力矩, hub 和监测器都发现不了。
  - SDK 提供了 `ms.timestamp` / `ms.hz`, 以后可以据此加陈旧检查 (尚未实现)。
- 力矩读失败走独立的 "torque" FaultCounter:
  - hold 模式下连续 `safety.fault_hold_after` 次会 HOLD。
  - log 模式下力矩路径挂了, 每个读拍都会记一条 `fault` 事件但永不升级 (日志会变多, 属于预期)。

## 3. 推理执行器: 预取 / 混合 / RTC 的请求时机

三个执行器都跑在后台单 worker 线程上 (ThreadDispatcher), 同时最多一个在途请求。共同参数:

- `policy.executor_params.infer_timeout_s` (默认 2.0): 在途请求超时。
- `policy.executor_params.first_infer_timeout_s` (默认 30): 启动 / HOLD 恢复后首个请求的超时, 给约 21 s 的 JIT 留余量。
- 饥饿拍 (ruling P2-R3):
  - 预取在途且未超时、块还没到 = STARVED。保持冻结目标, **不计故障**, telemetry `source="starved"`, 块到达时发一次
    `chunk_starved{ticks, max_consecutive}`。
  - 没有在途请求、超时、或 worker 卡死 = 故障, 走 FaultCounter → HOLD。
- worker 卡满 2 × 超时仍不返回时, 分发器**永久失效** (dead), 之后拒绝提交 → HOLD, 必须重开 run (再犯就重启 server)。
  - 不换线程重试, 原因是 openpi websocket 同一 socket 并发会导致回复错位, 这是安全问题。
  - InferTimeout 发生时 worker 仍在忙, 目前没有专门的"server 慢/卡, 超时需重开"提示 (deferred)。看 `policy_error` 事件即可。

### 3.1 prefetch lead 与实测推理 p99 (`bench_ref_prefetch`)

- **怎么测**:
  1. 先用 `bench_ref` (sync) 跑一轮, 在 `events.jsonl` 里看 `chunk` 事件的 `rtt_ms`, 或看 telemetry `infer_ms` (sync 下 = 阻塞推理耗时)。
  2. 取 p99。08-13 实测: chunk 边界停 200–250 ms, 稳态约 73 ms/帧。
  3. 再用 `bench_ref_prefetch` 跑一轮, 用 `realstack analyze <run_dir>` 看冻结占比, 并数 `chunk_starved` 事件。
- **判据**:
  - lead 拍数 × 控制周期 (33.3 ms) ≥ 推理 p99, 即 `lead ≥ ceil(p99 / 33.3 ms)`。且 lead ≤ H−1。
  - 冷启动之后 `chunk_starved` 应接近 0。
  - 冻结占比应从 sync 的约 43% 降下来。
  - lead 越大, 块内用到的 obs 越旧 (prefetch 是旧 broker 语义, 整段硬切, 不丢过期步)。不要无谓调大。
- **配置键**: `policy.executor_params.prefetch_lead` (默认 6, 与旧 AsyncPrefetchBroker 相同), `policy.executor_params.infer_timeout_s`。

### 3.2 blend_lead A/B (`bench_ref_blend`)

- 背景 (ruling P2-R4): blend 有独立的 `blend_lead=3`, 不复用 prefetch_lead=6。
  若用 6, H=8 时块一到就再请求, 交接窗口永久重叠, 效果近似持续重规划 + 滞后低通。3 约等于实测延迟 2–3 拍。
- **怎么测**:
  1. 同一摆位, 交错跑 `bench_ref_blend` 与 `bench_ref_blend --set policy.executor_params.blend_lead=2`
     (或 4、6), 每个配置 ≥ 4 次 (用 `realstack eval`, 见 README "评测协议")。
  2. 比较成功率 k/n、`realstack analyze` 的交接跳变和冻结占比、`chunk_starved` 次数。
- **判据**:
  - 在成功率不下降的前提下, 选交接跳变最小、`chunk_starved` 接近 0 的那个。
  - 若实测延迟拍数 (`chunk` 事件的 arrive_tick − request_tick) 经常 > blend_lead, 说明 lead 偏小, 会出现饥饿拍。
- **配置键**: `policy.executor_params.blend_lead` (默认 3)、`blend_steps` (默认 4; 0 = 对齐 + 硬切)、
  `blend_gripper` (默认 false, 二指夹爪不混合)。
- 已知限制 (deferred): 混合拍的 telemetry 没有权重字段; `gripper_dim=7` 是硬编码; 仲裁器给的保持拍 (非饥饿) 仍算"已执行"。

### 3.3 重规划率与 server 负载

- prefetch: 每块大约请求 1 次, 请求率 ≈ 1/H 拍。
- blend (lead=3) 与 RTC (`rtc_lead=6`, H=8): 触发条件在块一到达时几乎就满足, 实际效果是**持续重规划、单在途**。
  请求率约等于 1/推理延迟, 比 prefetch 高好几倍。
- **怎么测**: `events.jsonl` 里 `chunk` 事件数 ÷ 运行秒数 = 请求率; 在 Linux 上同时看 GPU 利用率与 server 日志。
- **判据**: server 往返 p99 不随请求率上升而劣化。上升了就说明 server 排队, 应降低重规划 (减小 lead)。
- **配置键**: `policy.executor_params.blend_lead` / `rtc_lead`。GPU 只剩 1 张卡时, 一次只起一条腿。

## 4. 流式 / MIT 后端 (`bench_ref_streaming` / `bench_ref_mit`)

这两个 profile 故意**不填** rate_hz / kp / kd, 加载即 `ConfigError`。标定后再填进 profile, 或临时用 `--set`。
非 movej 后端启动时会打印醒目的 WARNING (未经真机 A/B, 仅供实验)。

### 4.1 插值 rate_hz 与 CAN 带宽

- **怎么测**:
  1. 先在空中、离桌面足够远的姿态测, 从 `--set control.streaming.rate_hz=100` 起。
  2. 依次试 100 / 200 / 300 Hz。每档跑 30 s, 看后端 `status()` 的 `jitter_ms_p50/p99`、`errors`、`clamped`、`sent`。
     - 目前 `status()` 没有自动落进 RunRecord (deferred), 需要在 run 结束前用调试脚本读出来。
  3. 同时在另一终端用 CAN 工具看总线负载和错误帧。
     - MIT 每步发 7 帧 (每关节 1 帧), 500 Hz 即 3500 帧/s, 加上反馈帧会占掉 1 Mbps 总线的一大半, 所以上限要实测。
     - streaming_js 每步 1 条 move_js。
- **判据**:
  - jitter p99 < 2 × (1/rate_hz)。
  - `errors` = 0, CAN 无错误帧。
  - 臂运动听感 / 手感比 movej 平滑, 没有抖动或啸叫。
  - 满足这些条件的最高档, 再退一档作为默认值。
- **配置键**: `control.streaming.rate_hz` / `control.mit.rate_hz`。允许范围 (0, 500], NaN 和 inf 会被拒。
- 后端在每次发送前都按 `safety.max_joint_speed_rad_s / rate_hz` 逐关节钳在上一次实际发出的 q 附近 (`clamped` 计数)。
  这是 1 kHz 风格的最后一道限速, 防止两个目标背靠背推入时叠加超速。

### 4.2 MIT kp / kd (先低刚度再升)

- **怎么测**:
  1. 先在空中、急停在手的条件下, 用低刚度起步, 例如
     `"--set control.mit.kp=[5,5,5,5,5,5,5]" "control.mit.kd=[0.5,0.5,0.5,0.5,0.5,0.5,0.5]"`。
     这时臂跟随偏软, 会受重力明显下垂。
  2. 每次把 kp 翻倍 (5 → 10 → 20 → 40 …), kd 按 kd ≈ 0.1·√kp 的量级同步加。
     每档看跟随误差 (telemetry `state_*` 对 `safe_*`) 和有无振荡。
  3. 出现振荡或啸叫就退回上一档, 先加 kd 再试。
  4. `t_ff` (前馈力矩) 默认全 0, 只有确实需要补重力时才填, 且不得超过 SDK 逐关节范围 ±24/±24/±16/±16/±8/±8/±8 N·m。
- **判据**:
  - 静止时跟随误差 < 1°, 运动中误差 < 3°。
  - 无振荡; 夹取时接触柔顺, 不顶飞海绵。
  - 每个关节可以单独调 (7 个值)。
- **配置键**: `control.mit.kp` (7 个, 范围 (0, 500], kp = 0 软瘫被拒)、`control.mit.kd` (7 个, 范围 [0, 5], 负阻尼被拒)、`control.mit.t_ff`。
  realstack 比 SDK 限制更严。

### 4.3 stale_s (目标陈旧 → 故障)

- 含义: 后台线程发现最新目标已超过 stale_s 没更新时, 停止插值, 重复最后一次实际发出的 q, 并且
  `write_faults.fail("stale_target")` (每次陈旧只报一次)。恢复后从最后一次实际发出的 q 起步, 不会跳变。
- 默认 0.35 s: 同步 chunk 边界实测会卡 200–250 ms, 设 0.2 会在每个 chunk 都误报。stale_s 必须大于控制周期, 否则启动时拒绝。
- **怎么测**: 用 sync 执行器跑一轮, 看 `fault` 事件里有没有 `stale_target`, 以及它出现的位置 (是否都在 chunk 边界)。
  再用 prefetch / blend 跑一轮对比。
- **判据**:
  - 正常运行时 `stale_target` = 0。
  - 人为卡住 server (暂停进程) 时, 应在 stale_s 内报 `stale_target`, 并连续 `fault_hold_after` 次后 HOLD。
  - 若正常运行都有 `stale_target`, 先换 prefetch / blend 消掉边界停顿, 再考虑加大 stale_s。
- **配置键**: `control.streaming.stale_s` / `control.mit.stale_s` (默认 0.35)。

### 4.4 write_faults 在新后端里按"每次发送"计数

- streaming_js / mit 的 `write_faults` 按**每次发送** (rate_hz, 例如 100 Hz) 计数, 不是按控制帧 (30 Hz)。
- `safety.fault_hold_after=3` 在 100 Hz 下意味着连续约 **30 ms** 发送失败就 HOLD, 比 movej (约 100 ms) 敏感得多。
- **怎么测**: 跑 10 分钟以上, 数 `fault` 事件里 `write` 来源的条数和最长连续段。
- **判据**:
  - 正常运行下, 因 write 连续失败导致的 HOLD 次数为 0。
  - 若偶发单次失败就触发 HOLD, 可按 rate_hz / 30 的比例提高阈值 (例如 100 Hz 时取 10, 相当于约 100 ms)。
  - 注意 `fault_hold_after` 是全局键, 会同时影响 arm / cam / torque 的计数器。
- **配置键**: `safety.fault_hold_after` (全局, 默认 3)。
- 后台线程异常时会 `motion_step_error` + fail; 线程死后 `motion_thread_dead` 事件 + 控制台一行 **只报一次**,
  `set_target` 按拍 fail 直到 HOLD (计数达 `fault_hold_after`), 到 HOLD 后不再 fail (不刷 `fault` 事件);
  resume 后线程仍死 -> 又 fail 到 HOLD, 不会恢复下发。看到这条就停下重启, 别反复 resume。

### 4.5 模式切换 / SDK 符号 / stop() 后的臂行为 (只能上机确认)

- **从 home 切进 JS / MIT 模式**:
  - 回 home 用 move_cpv (位置模式), 之后由 SDK 的 `_maybe_set_motion_mode` 自动切到 JS / MIT 模式。
  - 怎么测: 空中、低速, 观察切换瞬间有无跳动或抱闸声; 看 SDK 有无模式切换报错。
  - 判据: 切换无跳变, 首段从 start() 时读到的实测 q 起步。
- **SDK v_des 符号**:
  - pyAgxArm nero 的 `move_mit` 内部对 joint != 6 的关节做了 `v_des *= -1`。
  - realstack 传物理方向的 v_des, 依赖 SDK 自己补偿, 不重复取反。
  - 怎么测: 低 kp、kd 稍大时让单关节匀速运动, 看阻尼方向是"拖慢"还是"推着走"。
  - 判据: 每个关节都表现为阻尼 (拖慢)。若某关节推着走, 说明符号错了, 立即停, 报 bug。
- **stop() 之后**:
  - 后台线程只是停止发送, 臂保持最后一条 JS / MIT 指令。
  - MIT 下这意味着最后的 kp/kd 仍在起作用, 臂不会软瘫, 但也不会再跟随。
  - 怎么测: 运行中 Ctrl+C, 观察臂是否停在原地、有无下垂或漂移, 再 `recover` 回 home。
  - 判据: 停在原地; 下垂 < 2°。
- MIT 某个关节写失败时, `_anchor` 不更新, 重同步起点可能比已收到新 q 的关节落后最多一个插值增量 (已知, 影响很小)。
- `jitter_ms_*` 测的是发送尝试的间隔, 不是 CAN 层时序。

### 4.6 Ruckig 平滑 (`control.streaming.smoothing`, 2026-11-14 D43 / D45)

- **是什么**: streaming_js 下由 `control/online_ruckig.py` 的在线生成器跟踪插值参考, 命令流 v / a / j 全程限幅。
  VLA streaming profile (`b3_streaming` / `main` (原 b3_dagger) / `bench_ref_streaming` / `bench_ref_dagger_fast`) 打开;
  采集 (`collect_software_fast`) 保持关; 运行时只对策略驱动的拍生效, 遥操 / 接管段不平滑。
- **依赖**: conda new_machine 里 `pip install ruckig==0.19.4` (只用单目标调用, 不设 intermediate_positions)。
  没装时开了平滑的 profile 启动即拒绝; 不开平滑的 profile 不受影响。
- **v 上限**: 启动时只读读固件 max_spd (`get_joint_angle_vel_limits`, 读不到拒绝启动) x `hardware.speed_percent`,
  启动日志打印 `Ruckig 平滑: v=[...]`。DAgger profile 的 speed_percent 是 100, 即 v = 固件上限, 平滑只限 a / j。
- **第一次上机**: 空中、低速 `--set hardware.speed_percent=10`, 看动作是否顺、有无抖动或异响, 再逐步加到 30。
- **accel / jerk** (`accel_rad_s2` 20 / `jerk_rad_s3` 800 只是初值): 动作发闷、跟手慢 -> 加; 有冲击声 -> 减。
- **HOLD / FAULT / 陈旧**: 不再"走到最后目标", 而是就地在 a / j 限内刹停 (按初值 < 0.06 rad), 不回退;
  上机量一次 HOLD 后的滑行距离。
- **关节限位** (czj 11-14: ROS 与 streaming 统一用钳位, 不整块拒绝): 跟踪在急停 / 折返处可能越过末目标 ~1°,
  生成器只拦"继续往外" —— 越过的那个关节钳在 `safety.joint_limits_file` 上并停下, 其它关节照常 (`limit_clamped` 计数);
  钳到的那一拍等同于没平滑时的"到限位硬停"。贴着限位跑 (6 月 raw 的 j6 常在 -43.5° 附近, 回放约 10% 的块会钳到)
  时看这个计数。
- **状态**: `status()["smoothing"]` 里有 active / hold / v / limit_clamped / ruckig_errors / sync_fallbacks;
  ruckig_errors > 0 时该拍保持在最后实际发出的 q 并报故障 (连续 3 次 -> HOLD)。

## 5. RTC (`policy.executor=rtc`) — **server 实现 inpainting 之前不要跑**

客户端只实现了协议与时间线 (承诺前缀 + 延迟估计 + 前缀一致性校验)。server 不做 inpainting 时, 新块每次都会与前缀不一致:
每次到达都会硬切, 并报 `rtc_prefix_mismatch`。czj 定: 暂不改 Linux server。

- **前置**: server 实现 inpainting, 并在契约 `supported_conditioning` 里声明
  `{committed_prefix, delay_steps, execution_horizon}`。
  - 启用方法: `--set policy.executor=rtc "policy.allowed_conditioning=[committed_prefix,delay_steps,execution_horizon]"`。
  - 非 RTC server 收到这些 conditioning 键时的行为**未测**。
- **线上格式** (要和 server 约定):
  - `committed_prefix` 为 float32, 形状 (k, D_wire), k == delay_steps。
  - 单位是 **server 输出空间** (shim 之后, b2_ref 为 deg/mm), 不是归一化空间。server 必须先逆 shim 再归一化, 然后 inpaint。
  - 冷启动时前缀为 (0, D) 或 (0, 0), delay_steps = 0。
  - 用 msgpack_numpy 序列化。
- **execution_horizon**: 目前发的是控制 horizon H (每块执行的步数)。
  有的实现 (例如 LeRobot RTCConfig) 把它定义为软 mask 区域, 所以**必须和 server 对齐含义**。
  长期看, RTC 前缀和延迟的空间应以 server 的完整预测 horizon (例如 pi05 的 50) 为准, 而不是 H=8。
- **delay_steps (d)**:
  - 以**控制拍**计, 不是 rtt/dt。默认 None = 最近 5 块 (到达拍 − 请求拍) 的中位数, 向上取整, 冷启动块不计。
  - d 被截到 [1, H//2], 因为 RTC 要求 2d ≤ H。截断时发一次 `rtc_delay_clamped` 并打印警告。
  - 延迟被低估、块晚到时会发 `rtc_late{stale, k, jump}`。
  - 怎么测: 跑一轮, 看 `chunk` 事件的 arrive_tick − request_tick 分布, 以及 `rtc_late` / `rtc_delay_clamped` 次数。
  - 判据: `rtc_late` 很少 (< 5% 的块); 没有 `rtc_delay_clamped`。若有截断, 说明需要更长的预测 horizon。
  - 配置键: `policy.executor_params.rtc_delay_steps` (None = 自动; 给整数 = 固定)。
- **prefix_atol**:
  - 默认 1e-3 (deg/mm), 对软 guidance inpainting 来说大概率太紧。
  - 怎么测: server 实现后跑一轮, 看 `rtc_prefix_mismatch` 的 `max_err` 分布。
  - 判据: 把 atol 设在正常块 max_err 的 p99 之上; 真正的错位 (例如前缀没被使用) 应远超该值。
  - 配置键: `policy.executor_params.rtc_prefix_atol`。
- **重规划率**: `rtc_lead=6` 在 H=8 时等于持续重规划 (这是 RTC 本意), server 负载约为 1/延迟。见 §3.3。
  配置键: `policy.executor_params.rtc_lead`。

## 6. 主臂 / 采集 (Plan 3)

> **2026-11-10 上机结论 (改写了 ① 的前提)**: NERO 固件 >= V1.12 下, 主臂 leader 模式发的 0x155-0x159 **本身就是关节 / 夹爪
> 控制帧**, 主从共一条总线时从臂直接执行; 从臂侧发 0x470 "关联动" **无效** (V112+ 只剩 leader / follower 两种模式,
> `set_normal_mode` 是 SDK no-op)。实测: BRINGUP 关联动后拖主臂, 从臂仍一比一跟随。因此:
> - **固件联动采集 (collect_linkage / nero_data_ui)** = 共总线, 正确, 不变。主从静止逐轴差 ≤ 0.6° (一一对应已核)。
> - **推理时主臂必须拔掉或断电** (否则主臂控制帧与 move_j 抢从臂)。接主臂的瞬间从臂会跳到主臂姿态, 接前先摆近。
> - **软件遥操 / DAgger** 必须**主臂单独一个 USB-CAN**, 两条总线不相连 (同 lerobot_robot_nero_dual / piper 双适配器方案):
>   `hardware.leader.source=standalone` + `hardware.leader.can_channel=<主臂适配器>` (`collect_software` / `bench_ref_dagger`
>   已改, 默认 "1", 上机按枚举确认)。schema 拒绝共总线软件遥操 (逃生: `teleop.allow_shared_bus=true`, 仅排障) 和主从同一 channel。
> - 下面 ① 改为: 主臂接到自己的适配器后, 是否仍持续发 0x155-0x159 (leader 模式自推) + 从臂是否不再跟随。
> - **已验证 (同日)**: 主臂单独适配器后仍以 223 Hz 自推 0x151/0x155-0x157/0x159/0x170, 从臂不再跟随; 软件遥操跑通。
> - **通道自动识别**: Windows agx_cando 通道号按枚举序 (重插会换)。连接前只读扫描 (`hw/nero/can_detect.py`), 配置的
>   `hardware.can_channel` 只当偏好, 不是从臂总线就自动换并告警; 主臂 `leader.can_channel: auto`。手动查看: `python -m realstack.apps.can_enum`。
> - 使能前总线身份核对 (`check_bus_identity`): 无从臂反馈 / 有主臂控制帧 -> 拒绝 (home / recover / run / collect_software)。
> - **⚠ 接线 (2026-11-10 拔线实测)**: 两个 USB-CAN **直接插电脑机身, 别和相机共用 hub**。相机 + 从臂 CAN 同一 hub 时
>   拔一根相机线 = 整个 hub 掉线: 从臂 CAN 先断 (cando_frame_send failed), 0.4-0.9 s 后两路相机断; 重插后两个适配器能枚举
>   但**一帧都收不到**, 改插机身才恢复 (同 08-13 "插 hub 枚举失败")。从臂失去指令时由固件原地停住 (实测没掉没动)。
> - 总线丢失处理: `safety.write_fault_stop_after` (collect_software(_fast) / bench_ref_dagger(_fast) = 50, 其余 None=旧行为):
>   写连续失败 50 次 -> FAULT + 停控制循环 -> UI 走"控制循环意外结束" (自动断开 + 弹窗); 故障事件超过 10 次后只按 2 的幂记录。
>   之后必须重启 UI 进程 (旧 SDK 句柄已死)。

Plan 3 上机验收建议顺序 (前面的是后面的前提): ① 0x15X 帧 → 关节一一对应 / 夹爪刻度 / 对齐容差 → ② 转发频率与 blend_s 手感
→ ③ 两种模式动力学对比 (定能否混训) → ⑤ 重打并启动新 exe → ④ UI realstack 后端采 1 条 + Linux `check_grip_lead`。

- **① 固件联动关闭后, 主臂是否仍发 0x15X 帧** (software_teleop 与 `bench_ref_dagger` 接管的共同前提):
  - 怎么测: 关掉固件主从联动 (`_set_leader_follower_config(0x00)`, 推理 BRINGUP 会做), 拖动主臂, 用 CAN 工具或
    `realstack` 主臂嗅探 (`hardware.leader.enabled=true`) 看有没有 0x151..0x15X 帧持续进来。
  - 判据: 帧持续进来 (频率与联动开时相当) → software_teleop 模式可用; **没有帧 → software_teleop 不可用, DAgger 接管 (t)
    也不可用**: 采集一律**保持固件联动 + 只读** (firmware_linkage / nero_data_ui), 并把现象报告回来 (Plan 3 的软件遥操设计前提不成立)。
  - 配置键: `hardware.leader.enabled`、`hardware.leader.source` (`sdk_bus` 复用 SDK 总线 | `standalone` 自开总线)。
- **确认 agx_cando 接口**:
  - standalone 模式按 `hardware.can_interface` 开总线 (Windows 默认 `agx_cando`, 即 SDK 驱动)。
  - candleLight 适配器在 `gs_usb` 下也许能用, 但未测。
  - 怎么测: SDK 未占总线时, `--set hardware.leader.source=standalone` 跑主臂嗅探, 看是否收到帧。
  - 判据: 能收到; 并且录一段原始 CAN 帧, 分别用新解码 (`can_sniffer.decode_*`) 与旧解码 (`legacy_ref/can_streamer.py`) 解,
    两者一致到 atol 1e-9 deg (ruling P3-R1 的含义是"同一批帧两套解码一致", 不是两个程序同时在线读数一致)。
  - 配置键: `hardware.can_interface`、`hardware.can_channel`。
- **主臂陈旧阈值**:
  - 配置键 `hardware.leader.stale_s` (默认 0.1 s)。
  - 判据: 正常拖动时不报陈旧; 拔掉主臂 CAN 后在 0.1 s 内报陈旧。
- **主臂夹爪刻度 (ruling P3-R2)**:
  - 主臂夹爪读数约 0–100 mm, 从臂实际开口约 76 mm, 两者刻度不一。软件遥操时从臂夹爪目标 = 主臂读数 × `teleop.leader_gripper_scale`,
    再裁到 `safety.gripper_limits_m`。默认 1.0 (= 不换算)。
  - 怎么测: 开固件联动 (firmware_linkage, 只读采集), 主臂扳机分别全开 / 全合, 同时记主臂 0x159 读数与从臂夹爪实测 mm
    (`realstack collect --profile collect_linkage` 的遥测或 nero_data_ui)。scale = 从臂全开 mm / 主臂全开 mm。
  - 判据: 软件遥操下, 主臂全开 / 全合时从臂开口与固件联动下的开口差 < 3 mm。
  - 配置键: `teleop.leader_gripper_scale`。
- **接管对齐容差**:
  - 关节 `teleop.align_tol_deg` (默认 5°)、夹爪 `teleop.align_tol_gripper_mm` (默认 10 mm, P3-R2)。超限拒绝接管 (`teleop_misaligned`),
    `force` 可越过。HOLD 中排队的切换 `teleop.pending_ttl_s` (默认 10 s) 后作废 (`source_switch_expired`)。
  - 怎么测: DAgger 运行 (`bench_ref_dagger`) 里, 操作员把主臂摆到从臂姿态附近按 `t`, 记录被拒次数与成功接管时的残差。
  - 判据: 熟练操作员 3 次内能接管成功; 接管瞬间从臂无可见跳动、夹爪不突开突合。
- **关节一一对应核验**: 软件遥操默认主臂关节 i → 从臂关节 i, 无偏置。上机时开固件联动静止若干秒, 比较主臂与从臂读数
  逐轴差 < 1°; 否则需要加偏置 (当前代码不支持, 需要先报告)。
- **混合时长 `teleop.blend_s`** (默认 0.5 s): 接管 / 交还的过渡。判据: 过渡期间无顿挫、无超速 (安全链仍逐拍限速 8°/拍)。
- **交还 (b) 的注意**:
  - 交还后先保持, 等新 chunk 到 (`handback_waiting`, 冷启动最长 30 s), 再混合过渡到策略。
  - 混合过渡期间策略侧 shapers 生效: 接管前已叠上的 intervention_bias 偏置会在第一拍一次回来 (安全链限速兜底), 不是逐拍 ramp;
    接管期间新按的偏置键也保留 (操作员意图, P2-R2), 交还后从已叠值起按 3°/拍 ramp。不想要就在交还前按 `r`。
  - 交还拍 shapers 走 on_resume: 接管前的 hover 强制闭爪 / 下扎 / latch 锁存全部取消, 不会在交还后复活。
  - **夹爪不混合 (P2-R4): 交还后夹爪立即取策略输出值**。人在接管中刚把海绵抓住、而策略此刻输出"张开"时,
    交还当拍 (sync) 或新 chunk 一到 (非 sync) **夹爪就会张开, 海绵掉落**。
    - 怎么测: 接管 → 手动闭爪抓住海绵 → 交还, 看夹爪。
    - 判据: 了解这个行为即可。要保持闭爪: 在接管中放下海绵再交还 (默认键位没有 `c`; 只有诊断键位 `intervention.preset=diagnostic` +
      `intervention_bias` shaper 时才能交还前按 `c` force_close)。
    - 配置键: 无 (行为由 P2-R4 决定)。
  - HOLD 中按 `b` 后超过 `pending_ttl_s` 才 resume, 该交还作废, resume 后回到遥操 (控制台有提示)。
- **firmware_linkage 开录前的联动检查 (Plan 3 T6)**:
  - `realstack collect --profile collect_linkage` 按 space 开录前连读 15 帧, 全部 max|主臂−从臂| 关节差 >
    `collect.linkage_check_tol_deg` (默认 5°) → 拒绝开录, 提示固件联动看起来是关的 (跑过 software_teleop / `realstack run` 之后
    联动不会自动恢复), 用 nero_data_ui 或厂家工具重新开联动。
  - 怎么测: 联动开着静止 / 慢拖时开录, 看实测主从差 (控制台 "联动检查 OK (主从差 x°)"); 再故意关联动, 确认会被拒。
  - 判据: 联动开着时从不误拒 (快速拖动时主从滞后可能 > 5°, 误拒就调大); 联动关时必拒。
  - 配置键: `collect.linkage_check_tol_deg`。
- **firmware_linkage 录制中联动监视 (T6 fix round 2)**: 开录前检查抓不住"联动关着、但主从恰好对齐静止"(刚跑完
  collect_software)。录制中连续 `collect.linkage_watch_frames` (默认 15) 帧 max|主−从| 关节差 > `collect.linkage_watch_tol_deg`
  (默认 15°) → 这些帧跳过 (`linkage_diverged`), 控制台告警 "从臂没跟主臂: 固件联动可能关着", 自动暂停。触发前最多 N−1 帧发散初期的帧
  已写入 episode, 不回删: 看到告警就 BACKSPACE 丢弃该条。
  - 怎么测: 联动开着快速拖动, 记录最大主从滞后 (预计 ≤ 8°), 确认从不误触发; 关联动后拖主臂, 确认 0.5 s 内暂停。
  - 判据: 正常采集 `skip_counts.linkage_diverged` = 0。配置键: `collect.linkage_watch_tol_deg`、`collect.linkage_watch_frames`。
- **software_teleop 里经过 h…g (HOLD 再恢复) 的 episode 请丢弃**: HOLD 期间不录帧 (`not_teleop`), 恢复后从臂经重入混合追上主臂,
  拼接处 state / action 都会跳变; 该条 BACKSPACE 丢弃重录。
- **software_teleop 退出后固件联动仍关闭** (2026-11-10 起 = 主臂在单独总线上, 物理上不联动): 退出时控制台会醒目提示 "固件联动仍关闭"。
  回到 firmware_linkage 采集 = 把主臂 CAN 线改接回从臂总线 (接回瞬间从臂跳到主臂姿态, 先摆近)。以下旧说法仅对共总线成立: 回到 firmware_linkage 采集前必须重开联动
  (上一条的开录检查会拦住忘了开的情况)。
- **firmware_linkage 从臂陈旧阈值**: 从臂关节 (嗅探 0x251-0x257) age > `hardware.leader.stale_s` 视为读不到 (跳过 arm_missing);
  旧代码不查。判据: 正常采集时 `skip_counts.arm_missing` ≈ 0。
- **software_teleop 录帧闸门**: 只在安全态 RUNNING 且来源 = teleop 时录帧 (HOLD / 混合 / 饥饿 → `not_teleop` 跳过计数)。
  上机核对: 按 h 再 g 时 episode 里没有冻结段。
- **两种模式的动作标签 (ruling P3-R3)**: episode action = 原始主臂读数 (夹爪未乘 `teleop.leader_gripper_scale`);
  software_teleop 实际命令 = clip(scale × 主臂夹爪)。meta 里记 `collect_mode` + `leader_gripper_scale`, 混训前按此对照。
  DAgger 导出要实际命令时取 RunRecord 的 target_* / safe_* 列, 不是 `extra_leader_*`。
- **② software_teleop 的转发频率与 `teleop.blend_s` 手感**:
  - **2026-11-10 脚本扫频结论 (无人, 正弦命令 -> 从臂实测, home 附近悬空)**: 瓶颈是**固件 move_j (带轨迹规划) 本身**:
    固定滞后 ~100 ms, 带宽 ~1 Hz; 周期 0.8 s (峰值 ~116°/s, 人手快拖量级) 时幅度只到 56-65%、滞后 ~320 ms。
    speed_percent 30/60/100 在 ≤50°/s 时无差别; 控制环 60 Hz + movej 不降滞后反而有顿挫 (每拍重规划)。
    **streaming_js (JS = move_mode J + MIT 0xAD, 无固件规划) 200 Hz + speed 100 + 控制环 100 Hz**: 滞后 ~105-120 ms (快慢一致),
    快动作幅度 86-90%, 最大误差 11.6° (movej 23°), 高频抖动 RMS ≤ 0.21° (无振荡); 代价: 慢速 ~5% 欠跟 + 静止关节 ~1° 稳态偏差。
    参照: 固件联动主臂发 0x151 = `06 06 64 AD` (linkage 模式, speed 100%, MIT 0xAD) @ 223 Hz。
    → profile **`collect_software_fast`** (control.hz 100 / streaming_js 200 Hz / speed_percent 100 / **collect.fps 30** 数据集帧率与
    控制环解耦)。已自测: 100 Hz 环 21 s 0 冻结, 录 1 条 180 帧 = 30 fps, 0 跳帧。**待人手 A/B (collect_software vs _fast)**。
  - 背景: 软件遥操每个控制拍转发一次主臂读数 (`control.hz`, 默认 30 Hz, movej), 每拍过安全链限速 8°/拍;
    固件联动是驱动器内部直连, 频率更高、延迟更低。
  - 怎么测: `realstack collect --profile collect_software` 慢拖 / 快拖主臂各 30 s, 事后 `realstack analyze <run_dir>` 看实际
    控制环频率 (dt 中位 / p99、冻结占比) 与 `safety_changes` 里限速触发的拍数; 手感上看从臂是否卡顿、滞后。再用
    `bench_ref_dagger` 做 10 次 t / b, 依次试 `--set teleop.blend_s=0.3` / `0.5` / `1.0`。
  - 判据 (**只对 `collect_software` run, 或 DAgger run 里的 teleop 拍**; DAgger 的 policy 段是 sync 执行器, 每 8 拍一次
    200–250 ms 推理停顿, 约 17 Hz 是设计如此, 不算不合格):
    - 有效频率 ≥ 25 Hz, 有效频率 = 1 / mean(dt) (= `realstack analyze` 报的 effective_hz);
    - dt p99 < 66 ms (= 2 × 33.3 ms, 正好是 analyze 的冻结阈值 dt > 2 × 名义周期, `eval/analyze.py`), 即冻结拍 < 1%;
    - 正常速度拖动时限速几乎不触发 (频繁触发说明转发跟不上, 从臂会滞后、录到的 state 被削平);
    - 接管 / 交还过渡无顿挫、无超速, 取手感最顺的最小 blend_s。
  - 配置键: `control.hz`、`teleop.blend_s`。
- **②b DAgger 快速控制环 (`bench_ref_dagger_fast`: control.hz 100 + streaming_js 200 Hz + speed 100 + `policy.action_hz` 30)**:
  - 背景: 接管段要跟手就得 100 Hz (上面扫频结论), 但策略动作必须仍按训练的 30 步/秒播放。`policy.action_hz` 让策略步按
    1/30 s 墙钟节拍前进 (`policy/rate.py`), 步间关节线性插值 (**比最新一步晚 ≤ 1 步 ≈ 33 ms**), 夹爪不插值; 执行器 / 请求 /
    lead / horizon / 饥饿 / `safety.fault_hold_after` 仍按策略步计; latch / hover / 偏置 ramp 的逐拍量按策略步换算到 10 ms 拍;
    录像 30 fps 网格; `realstack export` 自动重采样到 30 fps。全部只在假硬件上验证过。
  - 怎么测 (先 `--set teleop.enabled=false` 纯策略跑, 再开 DAgger):
    1. 纯策略同摆位各跑 3 次 `bench_ref_dagger` vs `bench_ref_dagger_fast`: 动作节奏 (下扎到闭爪的秒数) 应一致, 不能快 3.3 倍;
       `realstack analyze` 看 dt 中位 ≈ 10 ms; telemetry `extra_policy_step` 每秒增 ≈ 30。
    2. 看 sync 块边界: 推理阻塞 70-250 ms 期间控制环也停 (streaming 后端重复最后发出的 q), 之后应平滑续上不跳一步;
       `fault` 事件里不应出现 `stale_target` (同 §4.3, 阻塞超过 `stale_s` 0.35 s 才会)。若顿挫明显试 `--set policy.executor=prefetch`。
    3. DAgger 10 次 t / b: 接管段从臂跟手 (与 `collect_software_fast` 手感一致), 交还后策略从当前位姿平滑接上, 过渡 = `teleop.blend_s`
       秒 (不是拍数); 交还后 `handback_waiting` 期间从臂保持不动。
    4. 导出一条: `realstack export --runs <dir> --segments teleop` 的 manifest `params.fps` = 30、`inputs[].video.resample.n_rows`
       = 视频帧数; 抽查几帧图像与 state 同拍。
  - 判据: 1 的节奏差 < 10%; 2/3 无顿挫、无超速 (安全链名义 dt = 10 ms 时仍是 8°/33 ms 同一角速度); 4 帧数 ≈ 30 × 秒数。
  - 配置键: `policy.action_hz` (None = 一拍一步, 旧行为), `control.hz`, `control.streaming.rate_hz`, `hardware.speed_percent`。
- **③ firmware_linkage 与 software_teleop 采的数据动力学对比 → 决定能否混训**:
  - 怎么测: 同一操作员、同一摆位、同一动作 (抓海绵放桶), 两种模式**各采 5 条** (`collect_linkage` / `collect_software`)。
    逐条比较: 从臂轨迹平滑度 (关节速度 / 加速度的 RMS 或 jerk, 从 parquet 的 state 差分算)、跟踪延迟
    (action=主臂 与 state=从臂 的互相关峰值滞后, 单位帧), 以及过渡帧夹爪 lead-lag (`check_grip_lead`)。
  - 判据 (**controller 提议, 待 czj 确认**), 两条都满足 → 可以混训 (meta 里 `collect_mode` 保留, 训练时仍可分开统计):
    - **系统性跟踪延迟差 ≤ 1 帧**: 每条 episode 逐关节算 action(主臂) 与 state(从臂) 的互相关, 峰值做抛物线插值得到亚帧滞后,
      取各条中位数; 两种模式中位数之差 ≤ 1 帧。理由: ref 与 abs 两种标签约定的差别也就约 1 帧 (follower[t+1] vs leader[t]),
      真机上已能测出成败差异, 所以模式间 > 1 帧的系统滞后就不是可忽略的差异。
    - **平滑度: jerk RMS 比 ≤ 1.5×**: 从臂 state 三阶差分的 RMS (逐关节, 取各条中位数), software_teleop / firmware_linkage ≤ 1.5。
    - 任一条不满足 (software_teleop 更迟滞或更抖, 例如限速削峰) → **不混训**, 只用一种模式的数据, 或先调 ② 再重比。
      结论报给 Linux, 由训练对照最终拍板。
  - 配置键: 无 (结论决定数据集组成)。
- **nero_data_ui realstack 后端: 拔插 USB-CAN 后的"重连" (Plan 3 T8)**:
  - 背景: realstack 后端从不调 `robot.disconnect`; "重连" = 释放 + 重建 UI 侧实例, 复用同一个 SDK robot 及其已初始化的夹爪句柄
    (`init_effector_once`: pyAgxArm 每实例只许 init_effector 一次)。但 SDK 自己的 `robot.connect()` 在 `has_comm_error()` 时会
    **内部**调 `self.disconnect()` 再 `init_comm` (arm_driver_abstract.py:226-227) —— 这是 SDK 发起的 disconnect, 不是我们。
  - 怎么测: UI (realstack exe) 连上采一条 → 拔 USB-CAN (等 `can_died` 提示) → 插回 → 点"🔁 重连" → 看 Health 页主从关节帧在涨、
    从臂夹爪读数在变; 再录一条, 看 episode 侧车 `skip_counts.follower_gripper_missing` = 0、parquet 里 state 夹爪 ≠ action 夹爪。
  - 判据: 重连后关节 + 从臂夹爪都恢复。若关节恢复但夹爪读不到 (旧夹爪句柄绑在已重建的通信上), 录制会拒收这些帧并告警;
    此时只能重启 UI (= 新 SDK 实例), 并把现象报告回来 (需要改成"检测到 SDK 内部 disconnect 后重建 robot")。
    若 SDK 内部 disconnect 让臂红灯, 同样记录。
- **⑤ 打包的新 exe 在采集机上启动** (`nero_data_collector_realstack`):
  - 先**打包**: 主工作区 `dist/` 里**还没有** realstack exe (只有旧的 `dist/nero_data_collector/`; T8 在其 worktree 里打过的 round 0
    包不含 fix round 1 的 `init_effector_once` / `follower_gripper_missing` 拒帧 / P3-R5 / 开录前 1 帧联动检查, 不要用)。
    在仓库根 `PY -m PyInstaller nero_data_collector_realstack.spec --noconfirm` (约 7 min),
    产物 `dist/nero_data_collector_realstack/nero_data_collector_realstack.exe` (约 1.1 GB); 旧 exe `dist/nero_data_collector` 不动, 留作回退。
  - 怎么测: 采集机上双击启动 → Settings 里 Hardware backend 显示 realstack 且灰掉 ("本 exe 固定为 realstack") → 连接 →
    Health 页主臂 / 从臂关节帧在涨、两路相机有画面、从臂夹爪读数随扳机变。
  - 判据: 能启动 (无缺 DLL / 缺模块报错), 连接不使能臂、不改联动 (从臂仍跟主臂走), 断开 / 关窗后臂**不红灯**。
  - **源码运行的红灯风险 (`can_probe`)**: 源码运行 `python -m nero_data_ui` (realstack 后端) 点"连接"时, 旧的 `can_probe` 子进程
    仍会先跑: 另建 SDK 实例 connect 再 `robot.disconnect()` (`nero_data_ui/app/can_probe.py`)。exe 里跳过, 不受影响。
    怎么测: 源码运行 + `NERO_UI_BACKEND=realstack`, 点连接, 看 probe 结束时臂是否红灯 / 掉使能。判据: 不红灯 → 无需处理;
    红灯 → 采集只用 exe, 并报告回来 (要不要改 probe 单独决定, 本轮不动旧代码)。
  - 配置键: 无 (`NERO_UI_BACKEND` 环境变量可临时覆盖 exe 身份, 仅排障用)。
- **⑥ nero_data_ui software_teleop 模式 (2026-11-10 加; realstack 后端默认模式)**:
  - 背景: 新接线 (主臂单独 USB-CAN) 下旧的只读 UI 显示 "Leader joints silent" 采不了。UI 现在复用 CLI 的
    `SoftwareTeleopRig` (`collect_software_fast`): 连接 = 通道扫描 + 总线核对 + **使能** + 慢速对齐 + 对齐检查 + 后台控制循环;
    HOLD [H] / 恢复 [G] / 清故障 [X]; 录制走 TeleopGate + FollowerGripperGuard, 数据集 30 fps。只在假硬件上测过。
  - 怎么测 (先重打 exe, spec 已加 `realstack/profiles` + `realstack/calib` 数据文件):
    1. 启动 exe → 不应自动连接 (状态栏提示手动点连接); Settings 里 Collect mode = software_teleop, profile = collect_software_fast。
    2. 主臂摆到从臂附近 (< 45°) → 点 "🔌 连接": 左下角先显示扫描 / 对齐进度, 从臂慢速 (15%) 移到主臂, 之后显示红字
       "⚠ 软件遥操 [RUNNING] 从臂已使能"; Health 页 主臂总线 / 从臂总线 显示**扫描到的通道号** (应与 `python -m realstack.apps.can_enum` 一致),
       控制环 ≈ 100 Hz, 安全态 RUNNING。拖主臂, 从臂跟手感与 CLI `collect_software_fast` 一致。
    3. 点 HOLD (或按 H): 从臂立即停; 恢复 (G) 后经混合追上主臂。录制中按 HOLD → 自动暂停弹窗。
    4. 录 2 条 (SPACE / S) + 丢 1 条 (BACKSPACE), 侧车 `meta/realstack_episodes.jsonl`: `collect_mode=software_teleop`、
       fps 30、`skip_counts.not_teleop` 只在 HOLD 时出现、`follower_gripper_missing` = 0; parquet state 夹爪 ≠ action 夹爪。
    5. 故意让主臂离从臂 > 45° 点连接 → 弹窗 "软件遥操拒绝启动 … approach_max_deg", 从臂不动; 把主臂接回从臂总线点连接 →
       弹窗 "软件遥操连接失败 … 主臂控制帧" (总线身份核对), 不使能。
    6. "⏏ 断开" / 关窗: 控制循环停、臂**不红灯** (不 disconnect), 从臂保持使能停在原位; 再点连接 / "🔁 重连" 能重新开始
       (同一进程复用第一次建的 SDK robot, 不再扫描从臂通道, 同 firmware_linkage 重连策略; 主臂总线每次重开并重新扫描)。
       判据: 第二次连接的 BRINGUP_INFER (robot.connect 幂等 + enable + init_effector_once 复用夹爪句柄) 成功, 夹爪读数正常。
  - 判据: 以上全部符合; RunRecord (`<DATA_ROOT>/realstack_runs/<stamp>_ui_collect_software/`) 的 `realstack analyze` 有效频率 ≈ 100 Hz。
  - 已知限制: RunRecord 在内存里保留每拍 TickRecord 直到断开 (CLI 同), 100 Hz 长时间不断开内存会涨 (约数百 MB/小时) —— 采一批断开一次;
    源码运行的旧 `can_probe` 在 software_teleop 下不跑 (realstack 自己扫描)。
  - 配置键: UI Settings `collect_mode` / `collect_profile`; profile 内同 ② (`control.hz`、`teleop.*`)。
- **④ realstack UI 后端采 1 条 episode → Linux 现有 QA `check_grip_lead` 验收**:
  - 怎么测: 用 ⑤ 的新 exe (固件联动开着) 采 1 条完整抓取 (含闭爪 / 张爪过渡), scp 到 Linux, 跑现有 `check_grip_lead.py`
    (看过渡帧 lead-lag, 不看均值); 同时看 episode 侧车 `meta/realstack_episodes.jsonl` 的 `skip_counts`。
  - 判据: 过渡帧 state 夹爪 ≠ action 夹爪 (有 lead-lag 签名, 不是逐帧 0.000 = copycat); `skip_counts.follower_gripper_missing` = 0、
    `linkage_diverged` = 0、`arm_missing` ≈ 0; 与旧 exe 同摆位采的 1 条在 parquet 字段 / 形状 / 单位上一致。
  - 配置键: 无。

## 7. 评测前准备 (Plan 2b)

- **固定 5 个海绵摆位并拍照存档**:
  - 评测前在桌面上贴标记, 定好 5 个摆位 (编号 p1..p5, 与 `realstack eval new --positions p1,p2,p3,p4,p5` 一致)。
  - 每个摆位用 high 相机拍一张存档 (`realstack probe` 会保存相机帧)。
  - 建议存到 `runs/eval/<会话名>/positions/` 下, 文件名为 `p1.jpg` … `p5.jpg` (约定, 代码不读)。
  - 判据: 之后每次摆放都对照照片复位, 偏差 < 1 cm。换桌子或换相机位置就要重拍、开新会话。
  - 配置键: 无 (摆位名写在 `eval new --positions`)。
- 每个 profile 交错跑、每格 ≥ 4 次、每个 profile 合计 ≥ 20 次, 理由见 README "评测协议"。

## 8. resume 与夹爪 (操作员注意)

- HOLD 后按 `g` resume (ruling P2-R2):
  - **操作员意图保留**: `intervention_bias` 的偏置目标和 force_close / force_open 都保留, 偏置从当前值按 3°/拍继续 ramp。
  - **计时器复位**: `gripper_latch` 的锁存会被取消; `hover_force_close` 的下扎和强制闭爪会取消, 回到 idle。
- 后果: 如果 HOLD 前是 shaper (latch / force-close) 把夹爪闭上的, resume 后模型输出若是"张开", **夹爪会重新张开**,
  抓着的海绵可能掉落。
  - 怎么测: 用 `bench_ref_latch`, 在锁存期间按 h 再按 g, 看夹爪。
  - 判据: 了解这个行为即可。需要保持闭爪时, 在 resume 前按 `c` (force_close; 只在诊断键位 `intervention.preset=diagnostic` + `intervention_bias` shaper 下有, 默认键位没有)。
  - 配置键: 无 (行为由 P2-R2 决定)。
- `shaper/resume` 事件的 t 比实际早一拍 (deferred, 只影响日志对齐)。

## 9. 汇总: 需要上机填写的配置键

| 键 | 默认 | 节 |
|---|---|---|
| `hardware.camera_latency_file` | None (不扣延迟) | §0 |
| `safety.joint_limits_file` | `calib/joint_limits.yaml` (出厂表) | §1 |
| `hardware.sdk_joint_limits_from_safety` | false | §1 |
| `teleop.leader_gripper_scale` | 1.0 | §6 |
| `teleop.align_tol_deg` / `teleop.align_tol_gripper_mm` | 5° / 10 mm | §6 |
| `teleop.blend_s` | 0.5 s | §6 ② |
| `teleop.pending_ttl_s` | 10 s | §6 |
| `teleop.enabled` | false (`collect_software` / `bench_ref_dagger` 为 true) | §6 |
| `hardware.leader.enabled` / `hardware.leader.source` | false / `sdk_bus` | §6 ① |
| `control.hz` (software_teleop 转发频率) | 30 | §6 ② |
| `policy.action_hz` (策略动作频率, 与 control.hz 解耦) | None (= control.hz; `bench_ref_dagger_fast` 为 30) | §6 ②b |
| `collect.linkage_check_tol_deg` | 5° | §6 |
| `collect.linkage_watch_tol_deg` / `collect.linkage_watch_frames` | 15° / 15 帧 | §6 |
| `hardware.leader.stale_s` | 0.1 s (主臂 + firmware_linkage 从臂) | §6 |
| `safety.torque.thresholds_nm` / `every_n` / `mode` | 必填 (enabled 时) / 3 / log | §2 |
| `policy.executor_params.prefetch_lead` | 6 | §3.1 |
| `policy.executor_params.infer_timeout_s` / `first_infer_timeout_s` | 2.0 / 30 | §3 |
| `policy.executor_params.blend_lead` / `blend_steps` / `blend_gripper` | 3 / 4 / false | §3.2 |
| `control.streaming.rate_hz` | 必填 (streaming_js) | §4.1 |
| `control.mit.rate_hz` / `control.mit.kp` / `control.mit.kd` / `control.mit.t_ff` | 必填 / 必填 / 必填 / 0 | §4.1–4.2 |
| `control.streaming.stale_s` / `control.mit.stale_s` | 0.35 | §4.3 |
| `control.streaming.smoothing.enabled` / `accel_rad_s2` / `jerk_rad_s3` | false (VLA streaming profile 为 true) / 20 / 800 | §4.6 |
| `safety.fault_hold_after` | 3 (新后端按每次发送计) | §4.4 |
| `policy.executor_params.rtc_delay_steps` / `rtc_lead` / `rtc_prefix_atol` | None / 6 / 1e-3 | §5 |
| `hardware.leader.enabled` / `source` / `stale_s`, `hardware.can_interface` | false / sdk_bus / 0.1 / agx_cando | §6 |

## 10. 重力模型验证 (gravity-check)

目的: 看 URDF 重力模型 (`realstack.dynamics.gravity`) 能不能预测从臂的**静态**关节力矩。从臂在**固件位置控制**下
(逐关节 `move_cpv`, 不进 MIT) 慢速走 10 个姿态; 每个姿态停稳后采 2 s 电机力矩, 和模型预测逐关节比。
结果决定下一步: 模型能直接用 (MIT 重力补偿 / 力矩阈值扣重力), 还是要先做参数辨识。

- **姿态从哪来**: `realstack/calib/gravity_check_poses.yaml`。pose0 = SAFE_HOME, 其余 9 个**全是从臂在采集数据里真走过的帧**,
  每个都写了出处 (数据集 / episode / frame)。生成器 `--make-poses` 的过滤条件:
  - 在 `joint_limits_spec.yaml` 内留 ≥ 3°;
  - 用 SDK MDH 正运动学算: 法兰 / 腕心离基座 ≥ 0.25 m (v8 抓取时法兰最低 0.14 m);
  - 从 SAFE_HOME 出发的行程 (关节直线 + 等角速度两种近似) 途中 ≥ 0.20 m。
  - 挑选方法: 在 j2/j4/j6 (j3/j5 半权) 上让姿态尽量分散。
- **行程**: pose → SAFE_HOME → 下一个 pose。两个相邻姿态的最大关节差 ≤ 25° 时直接走 (现在这 10 个姿态彼此都超过 25°, 所以每个都经过 home)。
  速度临时降到 15%, 结束 / 出错 / Ctrl+C 时都会在 `finally` 里恢复 profile 值。
- **夹爪**: 全程不发指令, 保持当前开口; 每个姿态都会记录开口。
- **不需要主臂**。默认 profile `collect_software_fast`: 只用它的硬件段 (agx_cando 通道自动识别) 和 SAFE_HOME / 限位文件,
  不开相机, 也不连主臂。主臂可以拔掉, 也可以接在自己的适配器上; 但**不能接在从臂总线上**, 否则 `check_bus_identity` 会拒绝使能。

### 10.1 上机前提

- 从臂上电、绿灯; `conda activate new_machine`; **急停在手**。
- **清空桌面**: 海绵、桶、杂物都拿走。姿态都是采集时走过的, 但当时场景里的东西 (桶沿 / 相机支架) 现在位置可能不同;
  而且 home ↔ pose 的路径是关节空间插值, **不是**采集时走的那条路。p04–p07 法兰水平伸出约 0.5–0.56 m, 臂周围 0.7 m 内不能有人或物。
- 先跑一次只读体检: `python -m realstack probe --profile collect_software_fast` (确认总线身份 OK、关节读数正常)。

### 10.2 命令

```
# 1) 假臂演练 (不连硬件, 约 1 分钟; 熟悉提示和输出)
python -m realstack gravity-check --fake

# 2) 真机, 逐步确认 (默认: 每次移动前打印目标 deg, 按 Enter 才动, 输入 q 结束)
python -m realstack gravity-check

# 3) 模型当时还不可用 (realstack.dynamics 没合入 / URDF 没下载): 采集照常落盘, 之后离线对比
python -m realstack gravity-check --compare runs/gravity_check/<时间戳>
```

其他参数: `--auto` (不逐步确认, 第一次真机**不要**用); `--settle 2.0` / `--sample 2.0` / `--hz 50`;
`--speed 15`; `--tol-deg 1.5`; `--move-timeout 60`; `--fit-offsets` (payload 拟合时另加逐关节偏置, 见 10.4;
`--compare` 时也能加); `--profile` / `--set` (同其他命令)。

### 10.3 操作员会看到什么

1. 连接: BRINGUP (总线身份核对 → 使能 → 关联动关闭)。失败会直接报错退出, 臂不动。
2. 每段移动前打印 `[gravity] 目标 <名字>: <7 个关节 deg>; 最大关节行程 X deg`, 然后问 `移到 ...? [Enter=执行 / q=结束]`。
   **先目测目标方向安全再按 Enter**。
3. 到位后打印 `[k/10] 到位 pXX; 静置 2.0 s 后采样 2.0 s ...`, 接着打印样本数和 7 个力矩中位数 (Nm)。
   如果出现 "力矩读数全程一个值都没变" 的警告, 说明 SDK 缓存帧可能冻住了 (CAN 卡住), 这次数据不可信。
4. 10 个姿态做完后问 `回 SAFE_HOME? [Enter=回 / n=留在原地]`。
5. 最后打印对比表和结论, 输出目录 `runs/gravity_check/<YYYYmmdd_HHMMSS>/`, 里面有 `samples.npz` (每个姿态的原始 50 Hz 序列)、`table.csv`、`summary.txt`,
   以及 `fitted_payload.yaml` (模型可用且至少 3 个姿态时才有)。

**中止**:
- 任何时刻按 Ctrl+C: 不再发新的运动; 如果正在移动, 会把目标改成当前读数, 让臂停在原地 (固件位置保持)。
  然后 release 会话 (不 disconnect, 不会红灯)。已经测完的姿态照样落盘。
- 某段移动超时 (默认 60 s 没进 1.5° 容差): 序列立即停止, 臂冻结在当前位置, **不会自动回 home**。
  人确认周围安全后, 再跑 `python -m realstack home --profile collect_software_fast` 回 home。
- 遇到危险**直接拍急停**, 别等软件。

**时长**: 19 段移动 + 结尾回 home。按 15% 速度每段约 5–15 s 估, 每个姿态再加 4 s 测量, 再加上逐步确认的时间,
总共约 **10–15 分钟**。

### 10.4 结果怎么看

- 逐姿态逐关节: q (deg), 实测 tau, 模型 tau, 差值, 比值, 来向 (最后一段各关节的运动方向 +1/-1/0),
  采样 std。比值只在 |模型 tau| ≥ 0.3 Nm 时算。
- 逐关节汇总:
  - 误差 RMS;
  - 平均比值;
  - k0: 过原点最小二乘, tau_meas ≈ k0·tau_model;
  - k, b: 带偏置的最小二乘;
  - 达标判据: **误差 RMS < max(0.5 Nm, 15% × 模型 RMS)**。
- 结论:
  - 7/7 关节都达标 → **"模型可用"**;
  - 有关节不达标 → **"需要参数辨识"** (会列出哪些关节);
  - 少于 3 个姿态 → 样本不足。
- 怎么读这些数:
  - k0 ≈ 1 且 b ≈ 0: 模型对。
  - k0 一致地偏离 1 (例如 1.2): 质量 / 质心整体偏了, 或者 SDK 力矩刻度不对 → 做辨识 (或者先只拟合一个比例)。
  - k0 < 0: 符号约定反了 (程序会单独提示)。先查 SDK 力矩符号, 不要直接去辨识。
  - b 很大: 有恒定偏置 (力矩零漂, 或静摩擦集中在一个方向)。
  - p00 (SAFE_HOME) 的 j2 / j4 / j7 在固件限位外 (只有 move_cpv 能到)。如果只有 home 那一行偏得离谱, 可能是贴着机械 / 固件限位,
    先把它排除再看其余 9 个。
  - 同一关节残差的正负跟着 "来向" 走: 那是静摩擦。这时可以在同一姿态从两侧各逼近一次, 两次取平均。
- **末端 payload 拟合** (summary 最后一段):
  - 为什么要做: 离线核对时, SAFE_HOME 处模型 j2 / j4 只有实测的 0.91 / 0.66。怀疑末端有约 0.5 kg 没建模 (腕相机 + 支架?)。
  - 怎么拟合: link7 上一个点质量产生的重力矩, 对 (m, m·cx, m·cy, m·cz) 是线性的。所以用 j2..j7 × 全部姿态的残差
    (实测 − 裸臂模型) 做最小二乘, 直接解出末端质量和质心 (link7 系)。
  - 加 `--fit-offsets` 时, 每个关节再多拟合一个常数偏置 (吸收静摩擦 / 零漂)。偏置在 j2..j7 上明显不为 0, 说明有零漂或单向摩擦。
  - 输出:
    - 逐关节误差 RMS, 三列: 裸臂 / 默认 payload (0.548 kg) / 拟合 payload;
    - 两条结论: "结论 (默认 payload)" 和 "结论 (拟合 payload, 样本内拟合, 偏乐观)";
    - `fitted_payload.yaml`, 之后可以这样读回:
      `load_default_model(payload=load_fitted_payload(<run>/fitted_payload.yaml))`。
  - 怎么读:
    - 拟合质量 ≈ 0.55 + 相机支架, 质心在夹爪附近, 拟合后各关节都达标 → 只差末端质量, 不用做全参数辨识;
    - 拟合质量 ≤ 0 或 > 3 kg (程序会提示), 或者拟合后 j2 / j4 仍不达标 → 问题不在末端质量 (可能是连杆参数 / 力矩刻度 / 符号), 要做全辨识。
    - "拟合 payload" 那条结论是用同一批数据拟合再评估, 偏乐观。要确认, 再换一批姿态跑一次, 用 `--compare` 加载新 payload 去比。
- 判据 / 计算都在 `realstack/apps/gravity_check.py` 里 (`joint_stats` / `verdict` / `fit_payload`)。换模型后不用重跑真机, 用 `--compare` 重算即可。
- 配置键: 无 (结论用来决定 dynamics 层下一步怎么做)。

## 11. 常驻相机服务 (cam-service) 上机验收

只在真机上能确认的几项 (自动测试全部用假帧, 见 `realstack/tests/test_cam_service.py`)。先 `python -m realstack cam-service`
起服务 (预览窗口左 high 右 wrist), 另开终端做:

- **画面对不对**: 预览里 high / wrist 没有对调, 底部两路都是 `OK` 且约 30 fps。index 以**服务**的 profile 映射为准。
- **客户端走的是服务**: `python -m realstack probe` 启动行打印 `[cam] 相机来源: 服务 (pid N)`, 存下的 png 与预览一致;
  `run` / `collect` / UI 同样看这一行。没开服务时应打印 `直连 (没有相机服务在跑)` (= 旧行为)。
- **启动耗时**: 服务开着时 `run` 从启动到第一拍应少掉约 3 s (相机 open 从 DShow 协商 + 预热变成毫秒级 attach)。
- **延迟没变大**: 服务开 / 关各跑一次 `latency-probe --camera high` (再 wrist), median 应基本相同 (共享内存只多两次
  0.9 MB 拷贝, 亚毫秒); `align-check` 的相机间差也应不变。
- **多个客户端**: 服务开着时同时跑 probe + UI 预览, 两边都有画面。
- **服务被关 / 被杀**: run 运行中关掉服务窗口 (或任务管理器结束进程): 客户端帧冻住 -> 感知层判陈旧 -> `cam_*` 故障 ->
  HOLD (与拔相机同一路径)。再起服务, 客户端应自动续上 (Windows 接管同名段, 服务启动时打印 "接管了旧的共享内存"), 再 `g` 恢复。
- **互斥**: 再开第二个 `cam-service` 应直接退出 (退出码 2, 提示已有服务的 pid)。
- **拔相机**: 服务开着时拔 wrist 的 USB: 预览底部 wrist 变 `DISCONNECTED`, 客户端 `disconnected=True`; 插回后自动恢复
  (OpenCVCamera 每 1 s 重开)。
- 配置键: `hardware.camera_source` (auto 默认 / direct / service)。服务开着时 `direct` 会打不开相机 (被服务独占)。

## 12. 故障速查: 掉线 / 卡死 / 恢复 (2026-11-19 上机实录)

**先跑体检**, 它按下表逐项判断并在每个 FAIL 后面给出修复指令:

```
python -m realstack doctor                 # CAN / 主臂模式 / 相机枚举 / 相机服务帧率 / USB 选择性暂停
python -m realstack doctor --port 9235     # 再查推理 server (经 ssh 隧道)
python -m realstack doctor --reset-can     # 弹 UAC 点 "是": 软件重启所有 USB-CAN 适配器, 然后体检
python -m realstack doctor --fix-leader    # 主臂卡在受控模式时, 按 j7 上限认出主臂并切回零力拖动
```

固定条件: 相机和两个 USB-CAN 适配器**全插在同一个 USB 集线器上, 没有别的口** —— 不要去查拓扑 / 换口。
常驻相机服务 `python -m realstack cam-service --profile collect_software` 一直开着, **别关它的预览窗口** (关窗 = 退出)。

| 症状 | 判断 (doctor 显示) | 修复 |
|---|---|---|
| 跑了没反应、控制台什么都没打、runs 里事件为空 | `CAN: 打开通道时进程崩溃 (0xc0000374)` = 适配器卡在坏状态 | `doctor --reset-can`; 不行物理拔插两个适配器 |
| 跑着跑着两条臂同时 "CAN bus is not connected", 进 FAULT | `CAN: 两个通道都打得开但一帧都没有` | 先 `--reset-can`, 仍无帧就物理拔插两个适配器 (11-19 三次里两次要拔插) |
| 断线恢复后主臂硬邦邦、拖不动 / 下次启动通道识别报 "主臂可能停在受控模式" | `CAN: 主臂卡在受控模式 (chX)` (两条都是从臂帧) | `doctor --fix-leader`; 认不出就主臂断电重上电 |
| 启动即 HOLD, 原因 `cam_high x3` / `cam_wrist x3` | `相机服务: [...] 不出帧` | 关掉 cam-service 重开 (拔插过 USB 后常见); 跑回放 / 冒烟可加 `--set safety.camera_fault_hold=false` (**跑 VLA 不要加**) |
| cam-service 启动失败 "无法打开相机 index=N" | `相机枚举: Windows 认到 1 台` | 少的那台 USB 线两头重插, 可能要插 2-3 次; 两台都出现后再开 cam-service |
| 推理 run 连不上 server / `InvalidMessage` | `推理 server :PORT 连不上` | 开隧道 `ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:PORT:127.0.0.1:PORT A800x8`; server 在不在: `ssh A800x8 "ss -tlnp \| grep PORT"` |
| 控制环卡住 (事件停在某一拍, 进程还在) | — | Ctrl+C 结束 (别关窗口, 让它尽力切回主臂), 然后跑 doctor。主臂镜像的 SDK 调用已在后台线程, 卡住 >1 s 只判镜像 FAULT 不再卡控制环 |

补充:
- **主臂受控时的固件上限** j4 <= 123 / j7 <= 90 (从臂 126 / 98); `set_joint_angle_vel_limits` 对主臂写不进 (11-19 试过放宽 / 收窄都读回原值)。
  main (原 b3_dagger) 起步位因此用 `safe_home_dagger.yaml` (j4 121 / j7 87); 对齐检查按 "主臂 vs 裁到主臂可达范围的从臂" 比 (超出 >10° 仍拒)。
- **主臂切受控用 `set_follower_mode()` (0xFC)**, 不是 linkage 0x00 (协议 "无效")。切换 0.2 s / 切回 0.1 s, 跳 <= 0.55°。
- **USB 选择性暂停** 11-19 已关 (交流 / 直流都 0)。重新打开过的话 (管理员):
  `powercfg /setacvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 0`
  (`/setdcvalueindex` 同参数), 再 `powercfg /setactive SCHEME_CURRENT`。
- **默认速度一律 30%** (从臂 + 主臂镜像); 回 home 自动减半 = 15%; 要快临时 `--set hardware.speed_percent=N`。
- **按键**: t 接管 / b 交还 / a 主臂重新对齐 / h 暂停 / g 恢复 / x 清故障。输入法要切英文 (中文模式下按键会被当成未定义字符)。
