"""openpi_a32 契约: A 线嵌套 pad-32 state + 224x224 resize_with_pad 图像。

对标: vla/nero_env.py:523-574 get_observation + vla/protocol.py:46-53 键名; openpi_client.image_tools.resize_with_pad。
差异: 不含 brighten/viz/mp4 副作用 (交 L8); 相机失帧不再补全零图 (由 SensorHub 沿用最后一帧+stale 标记)。
"""
from __future__ import annotations

import numpy as np
from openpi_client import image_tools

from realstack.core.types import JointTarget

from .base import CAM_HIGH, CAM_WRIST, check_conditioning, contract_registry, decode_deg_mm, encode_state8

IMG_H = IMG_W = 224
STATE_DIM_MODEL = 32


@contract_registry.register("openpi_a32")
class OpenpiA32Contract:
    name = "openpi_a32"
    supported_conditioning = frozenset()
    action_dim = 32

    def encode(self, snap, prompt: str, conditioning: dict) -> dict:
        check_conditioning(self, conditioning)

        def _img(cam):
            rgb = np.array(snap.images[cam].value.rgb, dtype=np.uint8)
            return image_tools.resize_with_pad(rgb, IMG_H, IMG_W).astype(np.uint8)

        state = np.zeros(STATE_DIM_MODEL, dtype=np.float32)
        state[:8] = encode_state8(snap)
        return {
            "observation/image": _img(CAM_HIGH),
            "observation/wrist_image": _img(CAM_WRIST),
            "observation/state": state,
            "prompt": prompt,
        }

    def decode(self, actions: np.ndarray) -> list[JointTarget]:
        return decode_deg_mm(actions)
