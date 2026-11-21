"""Deterministic JSON-compatible serialization for RPent RPC envelopes."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any

import numpy as np


class SerializationError(ValueError):
    pass


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        if not np.all(np.isfinite(value)):
            raise SerializationError("non-finite ndarray cannot be serialized in an RPC contract")
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (tuple, list)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise SerializationError("non-finite float cannot be serialized in an RPC contract")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise SerializationError(f"unsupported RPC value {type(value).__name__}")
