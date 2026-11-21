"""协议常量 — Windows client 与 Linux openpi server 共享。

详细协议见 docs/05_vla_server_protocol.md (v0.3, 2026-06-06)。
对端: openpi WebsocketPolicyServer (Linux) + Pi0.5 模型。
"""

# === 网络 ===
# 默认走 SSH 隧道转发到 localhost,在 Linux 服务器侧监听 127.0.0.1:9095
HOST = "localhost"
PORT = 9095

# === 任务 prompt (训练集只有一条) ===
TASK_PROMPT_DEFAULT = "pick the pink sponge and place it in the blue bucket"

# === 图像规格 ===
# Pi0.5 输入分辨率固定 224×224,client 端用 resize_with_pad 等比缩放
IMG_H = 224
IMG_W = 224
IMG_CHANNELS = 3

# === 维度 ===
# NERO 真机维度: 7 个关节 (deg) + 1 个夹爪 (mm) = 8
STATE_DIM_NERO = 8
ACTION_DIM_NERO = 8
# Pi0.5 model 固定 32 维 input/output,client 端 pad 前 24 维 0
STATE_DIM_MODEL = 32
ACTION_DIM_MODEL = 32

# === 推理 chunking ===
# 必须 = server 模型 action_horizon (chunk 长度). client broker 按它索引 chunk[step],
# 设大于实际 chunk 长度会越界崩。消耗全部步后换 chunk (不切片不丢弃)。
# v2-v7 (2026-06-07): chunk_size=16 (DROID 配方); v8 (2026-06-17): czj 改 10 (=官方 pi05_libero 值)
ACTION_HORIZON = 8  # 2026-08-08 czj 定"方案C": 七条 backbone 全体统一 8, 保内部可比性
# (上界被 oft 卡死 — 它 chunk 只吐 8 行, broker 是 x[cur_step] 直接索引, cur_step=8 就越界)
# 历史: v8~ref 生产线 = 10 (官方 pi05 默认); v2-v7 = 16; v1 时 50→25→5→1 试过
# ⚠️ 改回 ref 生产线复现历史成绩时要记得改回 10

# === 控制频率 ===
# 训练数据 30Hz,真机执行也必须 30Hz (chunk timing 跟训练标定一致).
# 之前用 50Hz 是 ALOHA 配方 (ALOHA 训练 50fps), 不适合我们 NERO (30fps).
# 错配后 chunk[t] 物理 timing 偏差 ~107ms, model 在 chunk[15] 预期闭爪时
# 真机状态实际还在 chunk[12-13], 下一次推理看 state 不符合预期 → 反复 retry.
CONTROL_HZ = 30

# === Observation key (与 NeroInputs / nero_policy.py 对齐) ===
OBS_KEY_IMAGE = "observation/image"          # high cam
OBS_KEY_WRIST = "observation/wrist_image"    # wrist cam
OBS_KEY_STATE = "observation/state"
OBS_KEY_PROMPT = "prompt"

# === Response key (openpi server 标准格式) ===
RESP_KEY_ACTIONS = "actions"
RESP_KEY_TIMING = "server_timing"
