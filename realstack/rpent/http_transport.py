"""RPent-compatible HTTP/JSON transport for the NERO environment facade.

The upstream RPent client posts method, positional args and keyword kwargs to
/call. Business leases remain independent of the optional transport session id,
so this adapter deliberately avoids a global facade lock.
"""
from __future__ import annotations

import base64
from dataclasses import fields, is_dataclass
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Callable, Mapping

import numpy as np

from .errors import ErrorCode, RPentError

DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024


def _decode_wire(value: Any) -> Any:
    """Decode the ndarray/scalar tags used by the RPent HTTP client."""
    if isinstance(value, list):
        return [_decode_wire(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "__ndarray__" in value and set(value) <= {"__ndarray__", "dtype", "shape"}:
        try:
            dtype = np.dtype(value["dtype"])
            shape = tuple(int(size) for size in value["shape"])
            raw = base64.b64decode(value["__ndarray__"], validate=True)
        except (KeyError, TypeError, ValueError) as error:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid ndarray wire value") from error
        if dtype.hasobject or any(size < 0 for size in shape):
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "unsafe ndarray dtype or shape")
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if len(raw) != expected_bytes:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "ndarray byte length does not match shape")
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if "__npscalar__" in value and set(value) <= {"__npscalar__", "dtype"}:
        try:
            dtype = np.dtype(value["dtype"])
            if dtype.hasobject or dtype.shape:
                raise TypeError
            return dtype.type(value["__npscalar__"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid numpy scalar wire value") from error
    return {str(key): _decode_wire(item) for key, item in value.items()}


def _prepare_wire(value: Any) -> Any:
    """Convert dataclasses and enums while retaining ndarrays for base64 encoding."""
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _prepare_wire(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Enum):
        return _prepare_wire(value.value)
    if isinstance(value, (np.ndarray, np.generic)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _prepare_wire(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_prepare_wire(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise RPentError(ErrorCode.INTERNAL, f"unsupported RPC result type {type(value).__name__}")


class _NumpyEncoder(json.JSONEncoder):
    """Encode arrays exactly as the RPent HTTP transport expects."""

    def default(self, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            contiguous = np.ascontiguousarray(value)
            if contiguous.dtype.hasobject:
                raise TypeError("object ndarrays are not supported")
            return {
                "__ndarray__": base64.b64encode(contiguous.tobytes()).decode("ascii"),
                "dtype": str(contiguous.dtype),
                "shape": list(contiguous.shape),
            }
        if isinstance(value, np.generic):
            item = value.item()
            if value.dtype.kind in "biuf" and isinstance(item, (bool, int, float)):
                return {"__npscalar__": item, "dtype": str(value.dtype)}
        return super().default(value)


class NeroRpcDispatch:
    """Dispatch the RPent HTTP call shape directly to NeroEnvFacade methods."""

    def __init__(self, facade: Any) -> None:
        table = facade.method_table()
        if not isinstance(table, Mapping) or not all(
            isinstance(name, str) and callable(handler) for name, handler in table.items()
        ):
            raise TypeError("facade.method_table() must return callable wire methods")
        self._methods: dict[str, Callable[..., Any]] = dict(table)

    def __call__(
        self,
        method: str,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        *,
        session_id: str | None = None,
    ) -> Any:
        # Transport sessions never confer realstack write authority.
        del session_id
        if method == "healthz":
            return {"status": "ok"}
        handler = self._methods.get(method)
        if handler is None:
            raise RPentError(ErrorCode.METHOD_NOT_FOUND, f"unknown RPC method {method}")
        if not isinstance(args, tuple) or not isinstance(kwargs or {}, Mapping):
            raise RPentError(ErrorCode.INVALID_ARGUMENT, "RPC args/kwargs have invalid types")
        return _prepare_wire(handler(*args, **dict(kwargs or {})))


def _error_response(error: BaseException) -> dict[str, Any]:
    if isinstance(error, RPentError):
        payload = error.as_dict()
    else:
        payload = RPentError(ErrorCode.INTERNAL, "unhandled server error").as_dict()
    return {"ok": False, "error": payload}


class _NeroHttpHandler(BaseHTTPRequestHandler):
    server: "NeroHttpRpcServer"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        del format, args

    def do_POST(self) -> None:
        if self.path != "/call":
            self.send_error(404)
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > self.server.maximum_request_bytes:
                raise RPentError(
                    ErrorCode.INVALID_ARGUMENT,
                    "RPC request body has an invalid size",
                    details={"bytes": content_length},
                )
            request = json.loads(self.rfile.read(content_length))
            if not isinstance(request, dict):
                raise RPentError(ErrorCode.SCHEMA_MISMATCH, "RPC request must be an object")
            method = request.get("method")
            raw_args = request.get("args", [])
            raw_kwargs = request.get("kwargs", {})
            if not isinstance(method, str) or not method:
                raise RPentError(ErrorCode.INVALID_ARGUMENT, "RPC method is required")
            if not isinstance(raw_args, list) or not isinstance(raw_kwargs, dict):
                raise RPentError(ErrorCode.SCHEMA_MISMATCH, "RPC args/kwargs have invalid types")
            result = self.server.rpc_dispatch(
                method,
                tuple(_decode_wire(item) for item in raw_args),
                {str(key): _decode_wire(item) for key, item in raw_kwargs.items()},
                session_id=request.get("session_id"),
            )
            response = {"ok": True, "result": result}
        except (json.JSONDecodeError, UnicodeDecodeError):
            response = _error_response(
                RPentError(ErrorCode.SCHEMA_MISMATCH, "invalid JSON request")
            )
        except BaseException as error:
            response = _error_response(error)
        try:
            body = json.dumps(response, cls=_NumpyEncoder, allow_nan=False).encode("utf-8")
        except BaseException:
            body = json.dumps(_error_response(RuntimeError())).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


class NeroHttpRpcServer(ThreadingHTTPServer):
    """Concurrent RPent-compatible server owned by the composition root."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        facade: Any,
        *,
        maximum_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    ) -> None:
        if maximum_request_bytes <= 0:
            raise ValueError("maximum_request_bytes must be positive")
        self.rpc_dispatch = NeroRpcDispatch(facade)
        self.maximum_request_bytes = int(maximum_request_bytes)
        super().__init__(server_address, _NeroHttpHandler)
