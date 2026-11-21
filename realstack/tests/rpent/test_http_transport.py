import base64
from contextlib import contextmanager
import json
import threading
import time
import urllib.request

import numpy as np

from realstack.rpent.capabilities import (
    CalibrationState,
    CapabilitySnapshot,
    CapabilityState,
    CapabilityStatus,
    HealthState,
)
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.http_transport import NeroHttpRpcServer


class NumpyEncoder(json.JSONEncoder):
    def default(self, value):
        if isinstance(value, np.ndarray):
            return {
                "__ndarray__": base64.b64encode(value.tobytes()).decode("ascii"),
                "dtype": str(value.dtype),
                "shape": list(value.shape),
            }
        return super().default(value)


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if isinstance(value, dict):
        if "__ndarray__" in value:
            raw = base64.b64decode(value["__ndarray__"])
            return np.frombuffer(raw, dtype=value["dtype"]).reshape(value["shape"]).copy()
        if "__npscalar__" in value:
            return np.dtype(value["dtype"]).type(value["__npscalar__"])
        return {key: decode(item) for key, item in value.items()}
    return value


def call(base_url, method, args=(), kwargs=None, *, session_id=None, timeout=2.0):
    payload = {
        "method": method,
        "args": list(args),
        "kwargs": dict(kwargs or {}),
        "session_id": session_id,
    }
    request = urllib.request.Request(
        base_url + "/call",
        data=json.dumps(payload, cls=NumpyEncoder).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return decode(json.loads(response.read()))


@contextmanager
def server_for(facade):
    server = NeroHttpRpcServer(("127.0.0.1", 0), facade)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


class FakeFacade:
    def __init__(self):
        self.long_started = threading.Event()
        self.release_long = threading.Event()
        self.stop_calls = 0

    def method_table(self):
        return {
            "env.get_env_meta": lambda: {"runtime": "nero_real_env"},
            "env.observe": self.observe,
            "env.step": self.step,
            "robot.capabilities": self.capabilities,
            "env.vla_act": self.long_call,
            "env.heartbeat": self.heartbeat,
            "env.request_stop": self.request_stop,
            "fail.typed": self.fail_typed,
            "fail.internal": self.fail_internal,
        }

    def observe(self):
        return {
            "cam_high": np.zeros((4, 5, 3), dtype=np.uint8),
            "cam_wrist": np.ones((3, 2, 3), dtype=np.uint8),
        }

    def step(self, action, *, label):
        return {"shape": tuple(action.shape), "dtype": str(action.dtype), "label": label}

    def capabilities(self):
        status = CapabilityStatus(
            "control.cartesian",
            CapabilityState.UNAVAILABLE,
            calibration=CalibrationState.MISSING,
            health=HealthState.UNKNOWN,
            reason_code="MISSING_CALIBRATION",
            causes=("kinematics.ik",),
        )
        return CapabilitySnapshot(7, 12.5, {status.capability_id: status})

    def long_call(self):
        self.long_started.set()
        if not self.release_long.wait(2.0):
            raise RuntimeError("test gate timed out")
        return {"status": "COMPLETED"}

    def heartbeat(self, session_id, fencing_token):
        return {"session_id": session_id, "fencing_token": fencing_token}

    def request_stop(self):
        self.stop_calls += 1
        return {"stop_requested": True, "hold_confirmed": False}

    def fail_typed(self):
        raise RPentError(
            ErrorCode.STALE_REVISION,
            "request used stale state",
            details={"expected": 1, "actual": 2},
        )

    def fail_internal(self):
        raise RuntimeError("secret implementation detail")


def test_health_meta_ndarray_and_positional_argument_round_trip():
    facade = FakeFacade()
    with server_for(facade) as url:
        assert call(url, "healthz") == {"ok": True, "result": {"status": "ok"}}
        assert call(url, "env.get_env_meta")["result"] == {"runtime": "nero_real_env"}

        observation = call(url, "env.observe")["result"]
        assert observation["cam_high"].shape == (4, 5, 3)
        assert observation["cam_high"].dtype == np.uint8
        assert observation["cam_wrist"].shape == (3, 2, 3)
        assert np.all(observation["cam_wrist"] == 1)

        action = np.arange(16, dtype=np.float64).reshape(2, 8)
        result = call(url, "env.step", (action,), {"label": "two"})["result"]
        assert result == {"shape": [2, 8], "dtype": "float64", "label": "two"}


def test_capability_dataclasses_and_enums_become_rpent_json_values():
    with server_for(FakeFacade()) as url:
        result = call(url, "robot.capabilities")["result"]
    assert result["revision"] == 7
    item = result["items"]["control.cartesian"]
    assert item["state"] == "UNAVAILABLE"
    assert item["calibration"] == "MISSING"
    assert item["health"] == "UNKNOWN"
    assert item["causes"] == ["kinematics.ik"]


def test_long_vla_does_not_block_heartbeat_or_request_stop():
    facade = FakeFacade()
    with server_for(facade) as url:
        completed = []
        worker = threading.Thread(
            target=lambda: completed.append(call(url, "env.vla_act", timeout=3.0))
        )
        worker.start()
        assert facade.long_started.wait(1.0)

        started = time.monotonic()
        heartbeat = call(
            url,
            "env.heartbeat",
            kwargs={"session_id": "session", "fencing_token": 3},
        )
        stop = call(url, "env.request_stop")
        elapsed = time.monotonic() - started

        assert elapsed < 0.5
        assert heartbeat["result"] == {"session_id": "session", "fencing_token": 3}
        assert stop["result"] == {"stop_requested": True, "hold_confirmed": False}
        assert facade.stop_calls == 1

        facade.release_long.set()
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert completed[0]["result"] == {"status": "COMPLETED"}


def test_stable_error_is_preserved_and_internal_details_are_hidden():
    with server_for(FakeFacade()) as url:
        typed = call(url, "fail.typed")
        internal = call(url, "fail.internal")
        missing = call(url, "missing")

    assert typed == {
        "ok": False,
        "error": {
            "code": "STALE_REVISION",
            "message": "request used stale state",
            "retryable": False,
            "details": {"expected": 1, "actual": 2},
        },
    }
    assert internal["error"]["code"] == "INTERNAL"
    assert "secret" not in str(internal)
    assert "traceback" not in internal
    assert missing["error"]["code"] == "METHOD_NOT_FOUND"
