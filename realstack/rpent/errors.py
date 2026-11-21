"""Stable RPent runtime errors."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    METHOD_NOT_FOUND = "METHOD_NOT_FOUND"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    SESSION_BUSY = "SESSION_BUSY"
    LEASE_EXPIRED = "LEASE_EXPIRED"
    STALE_FENCING_TOKEN = "STALE_FENCING_TOKEN"
    STALE_REVISION = "STALE_REVISION"
    DUPLICATE_REQUEST_CONFLICT = "DUPLICATE_REQUEST_CONFLICT"
    INVALID_STATE = "INVALID_STATE"
    CAPABILITY_UNAVAILABLE = "CAPABILITY_UNAVAILABLE"
    CALIBRATION_MISSING = "CALIBRATION_MISSING"
    CALIBRATION_INVALID = "CALIBRATION_INVALID"
    OBSERVATION_STALE = "OBSERVATION_STALE"
    OBSERVATION_UNSYNCED = "OBSERVATION_UNSYNCED"
    ACTION_REJECTED = "ACTION_REJECTED"
    SAFETY_REJECTED = "SAFETY_REJECTED"
    WATCHDOG_TIMEOUT = "WATCHDOG_TIMEOUT"
    POLICY_UNAVAILABLE = "POLICY_UNAVAILABLE"
    POLICY_TIMEOUT = "POLICY_TIMEOUT"
    RESOURCE_BUSY = "RESOURCE_BUSY"
    NEEDS_OPERATOR = "NEEDS_OPERATOR"
    HARDWARE_FAULT = "HARDWARE_FAULT"
    INTERNAL = "INTERNAL"


@dataclass(eq=False)
class RPentError(Exception):
    code: ErrorCode
    message: str
    retryable: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.code.value}: {self.message}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "retryable": self.retryable,
            "details": dict(self.details),
        }
