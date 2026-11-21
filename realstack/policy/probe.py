"""启动探针: 部署前推理一次, 校验 server 返回的 chunk 形状。

对标: 无直接成熟对象 (openpi 无客户端探针); 思路同 ros2_control on_configure 的自检。
差异: contract 仅按鸭子类型取 .name 做消息; obs 为已编码 dict, 不依赖 perception。
"""
import time

from realstack.core.errors import ContractError
from realstack.core.types import InferRequest


def check_server(client, contract, obs: dict, horizon: int, expect_action_dim: int) -> dict:
    name = getattr(contract, "name", "?")
    t0 = time.perf_counter()
    actions = client.infer(InferRequest(obs=obs, tick=0))
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if actions.ndim != 2:
        raise ContractError(f"[{name}] actions ndim={actions.ndim}, expected 2 (shape {actions.shape})")
    if actions.shape[0] < horizon:
        raise ContractError(f"[{name}] chunk length {actions.shape[0]} < horizon {horizon}")
    if actions.shape[1] < expect_action_dim:
        raise ContractError(f"[{name}] action dim {actions.shape[1]} < expected {expect_action_dim}")
    try:
        meta = client.metadata()
    except Exception:
        meta = None
    info = {"chunk_len": int(actions.shape[0]), "action_dim": int(actions.shape[1]),
            "latency_ms": latency_ms, "metadata": meta}
    # 2026-11-12 (D26 线上单位防呆): server 用 serve=False 的配置起时返回 rad + [0,1], agilex_b8 会把 rad 当 deg 解
    # (关节目标被拉向 ~0, 且不报错)。契约声明 wire_units 时: server metadata 不一致 -> 拒绝; 2026-11-16 D27 收尾
    # (czj 同意, 严格模式): server 没声明 wire_units (旧服务 / metadata 取不到) 也拒绝 —— 线上单位没核实就不动臂。
    want = getattr(contract, "wire_units", None)
    got = meta.get("wire_units") if isinstance(meta, dict) else None
    info["wire_units"] = got
    if want is not None and got != want:
        config = meta.get("config_name") if isinstance(meta, dict) else None
        why = "server metadata 没有声明 wire_units (旧服务?)" if got is None else "serve=False 起的服务?"
        raise ContractError(f"[{name}] server wire_units={got!r} != contract {want!r} "
                            f"(config={config!r}; {why} 拒绝连接)")
    return info
