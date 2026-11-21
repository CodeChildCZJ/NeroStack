"""agilex_b8 契约: 平级 8 维 state + 原图 (480x640) 观测, 动作前 8 列 deg/mm。

对标: experiments/agilex_route/client_b.py::build_b_obs (AgileX 官方栈 DROID 8 维模板) + openpi droid_policy 输入。
差异: 图像来自 SensorHub 的 RGB Image (不再在此 BGR->RGB); 夹爪 m 在此换成 mm (*1000); 与旧实现逐字节一致。
      Plan 2a T5: supported_conditioning 由构造参数给 (配置 policy.allowed_conditioning), 默认空; conditioning 不进
      obs dict (transport 另放 "conditioning" 键), 只做声明检查。
      image_resize (2026-11-11, 默认 None = 原图): 给 N 则两路图像先 openpi_client.image_tools.resize_with_pad(N, N)
      再发 —— 与 server ResizeImages 同一函数且对 N x N 输入恒等, 模型输入逐字节不变, 只减上传量 (远程 server 用)。
"""
from __future__ import annotations

import numpy as np

from realstack.core.types import JointTarget

from .base import CAM_HIGH, CAM_WRIST, check_conditioning, contract_registry, decode_deg_mm, encode_state8


@contract_registry.register("agilex_b8")
class AgilexB8Contract:
    name = "agilex_b8"
    supported_conditioning = frozenset()
    action_dim = 8
    wire_units = "deg_mm"  # D26: 与 server serve 配置 policy_metadata["wire_units"] 核对 (policy/probe.py)

    def __init__(self, supported_conditioning=(), image_resize: int | None = None):
        self.supported_conditioning = frozenset(str(k) for k in supported_conditioning)
        self.image_resize = None if image_resize is None else int(image_resize)

    def _img(self, rgb) -> np.ndarray:
        a = np.array(rgb, dtype=np.uint8)
        if self.image_resize is None:
            return a
        from openpi_client import image_tools
        return np.asarray(image_tools.resize_with_pad(a, self.image_resize, self.image_resize), dtype=np.uint8)

    def encode(self, snap, prompt: str, conditioning: dict) -> dict:
        check_conditioning(self, conditioning)
        return {
            "observation/image": self._img(snap.images[CAM_HIGH].value.rgb),
            "observation/wrist_image": self._img(snap.images[CAM_WRIST].value.rgb),
            "observation/state": encode_state8(snap),
            "prompt": prompt,
        }

    def decode(self, actions: np.ndarray) -> list[JointTarget]:
        return decode_deg_mm(actions)
