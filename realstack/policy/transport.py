"""策略服务传输层: PolicyClient 协议 + openpi websocket 客户端 (自动 NO_PROXY)。

对标: openpi_client websocket_client_policy.WebsocketClientPolicy (直接复用, 原样包装)。
差异: 构造时自动把 host 追加进 NO_PROXY/no_proxy (本机 7890 代理会被 websockets 库读走致握手失败);
infer 接 InferRequest, 返回 (N,D) float32 并校验 2 维, conditioning 非空时放在 "conditioning" 键下。
      RTC 线上格式 (Plan 2a T5, executor=rtc): conditioning = {"committed_prefix": float32 ndarray (k, D_wire),
      "delay_steps": int k (== 前缀行数), "execution_horizon": int (目前 = 客户端控制 horizon H, 含义须与 server 约定)};
      前缀单位 = server 输出空间 (其 shim 之后, = 本客户端收到的 actions 的空间; b2_ref = deg/mm), 不是训练/归一化空间
      —— server 做 inpainting 前须先逆 shim 再归一化; 冷启动前缀形状 (0, D) 或 (0, 0) 且 delay_steps = 0 (不做 inpainting)。
      ndarray 经 openpi msgpack_numpy 序列化。
"""
import os
from typing import Protocol

import numpy as np
from openpi_client import websocket_client_policy

from realstack.core.errors import PolicyError
from realstack.core.registry import Registry
from realstack.core.types import InferRequest

transport_registry = Registry("transport")


def ensure_no_proxy(host: str) -> None:
    # Windows 环境变量大小写不敏感, 先合并两个名字再一起写, 避免互相覆盖
    items: list[str] = []
    for key in ("NO_PROXY", "no_proxy"):
        items += [x.strip() for x in os.environ.get(key, "").split(",") if x.strip()]
    items = list(dict.fromkeys(items))
    if host not in items:
        items.append(host)
    val = ",".join(items)
    os.environ["NO_PROXY"] = val
    os.environ["no_proxy"] = val


class PolicyClient(Protocol):
    def infer(self, req: InferRequest) -> np.ndarray: ...

    def metadata(self) -> dict: ...


@transport_registry.register("openpi_ws")
class OpenpiWsClient:
    def __init__(self, host: str, port: int):
        ensure_no_proxy(host)
        self._policy = websocket_client_policy.WebsocketClientPolicy(host=host, port=port)

    def infer(self, req: InferRequest) -> np.ndarray:
        payload = dict(req.obs)
        if req.conditioning:
            payload["conditioning"] = req.conditioning
        out = self._policy.infer(payload)
        try:
            actions = np.asarray(out["actions"], dtype=np.float32)
        except (KeyError, TypeError) as e:
            raise PolicyError(f"server response has no usable 'actions': {e!r}") from e
        if actions.ndim != 2:
            raise PolicyError(f"actions must be 2-D (N,D), got shape {actions.shape}")
        return actions

    def metadata(self) -> dict:
        return dict(self._policy.get_server_metadata())
