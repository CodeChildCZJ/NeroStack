"""RPC request/response envelope independent of HTTP, socket or gRPC."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Callable

from .errors import ErrorCode, RPentError
from .serialization import to_jsonable

RPC_SCHEMA_VERSION = "nero.rpent.rpc.v1"


@dataclass(frozen=True)
class RPCRequest:
    method: str
    request_id: str
    payload: Mapping[str, Any]
    schema_version: str = RPC_SCHEMA_VERSION

    def validate(self, *, maximum_payload_bytes: int) -> None:
        if self.schema_version != RPC_SCHEMA_VERSION:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, f"unsupported RPC schema {self.schema_version}")
        if not self.method or not self.request_id:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "method and request_id are required")
        encoded = to_jsonable(self.payload)
        import json
        size = len(json.dumps(encoded, separators=(",", ":")).encode("utf-8"))
        if size > maximum_payload_bytes:
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "RPC payload exceeds the configured limit", details={"bytes": size})


@dataclass(frozen=True)
class RPCResponse:
    ok: bool
    request_id: str
    result: Any = None
    error: Mapping[str, Any] | None = None
    schema_version: str = RPC_SCHEMA_VERSION


class RPCDispatcher:
    def __init__(self, methods: Mapping[str, Callable[..., Any]], *, maximum_payload_bytes: int = 1_000_000) -> None:
        self.methods = dict(methods)
        self.maximum_payload_bytes = int(maximum_payload_bytes)

    def dispatch(self, request: RPCRequest) -> RPCResponse:
        try:
            request.validate(maximum_payload_bytes=self.maximum_payload_bytes)
            method = self.methods.get(request.method)
            if method is None:
                raise RPentError(ErrorCode.METHOD_NOT_FOUND, f"unknown RPC method {request.method}")
            result = method(**dict(request.payload))
            return RPCResponse(True, request.request_id, result=to_jsonable(result))
        except RPentError as error:
            return RPCResponse(False, request.request_id, error=error.as_dict())
        except Exception:
            error = RPentError(ErrorCode.INTERNAL, "unhandled server error")
            return RPCResponse(False, request.request_id, error=error.as_dict())
