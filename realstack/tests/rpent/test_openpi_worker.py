"""Offline transport lifetime checks using the actual realstack dispatcher."""
import threading
import time

import numpy as np
import pytest

from realstack.apps.rpent_openpi_worker import NeroOpenPIWorker
from realstack.core.clock import FakeClock
from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.openpi_provider import NeroOpenPIProvider


class BlockingClient:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.requests = []
        self.response = np.zeros((10, 8))
        self.failure = None
        self.handshake = {"wire_units": "deg_mm", "model_horizon": 10}

    def metadata(self):
        return self.handshake

    def infer(self, request):
        self.requests.append(request)
        self.entered.set()
        assert self.release.wait(2.0), "test did not release inference"
        if self.failure is not None:
            raise self.failure
        return self.response.copy()


@pytest.fixture
def connection():
    client = BlockingClient()
    clock = FakeClock()
    worker = NeroOpenPIWorker(client, clock, join_timeout_s=0.05)
    try:
        yield worker, client, clock
    finally:
        client.release.set()
        worker.close()


def _drained_submit(worker, payload):
    deadline = time.monotonic() + 1.0
    while True:
        try:
            return worker.submit(payload)
        except RPentError as exc:
            assert exc.code is ErrorCode.RESOURCE_BUSY
            assert time.monotonic() < deadline, "old request never drained"
            time.sleep(0.001)


def test_cancel_does_not_reuse_busy_socket_or_deliver_old_result(connection):
    worker, client, _ = connection
    old = worker.submit({"prompt": "old"})
    assert client.entered.wait(1.0)
    old.cancel()
    with pytest.raises(RPentError) as raised:
        worker.submit({"prompt": "new"})
    assert raised.value.code is ErrorCode.RESOURCE_BUSY
    assert len(client.requests) == 1
    client.release.set()
    current = _drained_submit(worker, {"prompt": "new"})
    assert current.result(1.0).shape == (10, 8)
    with pytest.raises(RPentError, match="cancelled"):
        old.result(0)
    assert [r.obs["prompt"] for r in client.requests] == ["old", "new"]


def test_wait_timeout_invalidates_reply_without_starting_another_worker(connection):
    worker, client, _ = connection
    pending = worker.submit({})
    assert client.entered.wait(1.0)
    with pytest.raises(TimeoutError):
        pending.result(0.01)
    with pytest.raises(RPentError) as raised:
        worker.submit({})
    assert raised.value.code is ErrorCode.RESOURCE_BUSY
    client.release.set()
    _drained_submit(worker, {}).result(1.0)
    with pytest.raises(RPentError, match="cancelled"):
        pending.result(0)


def test_worker_copies_payload_and_uses_actual_metadata(connection):
    worker, client, _ = connection
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    payload = {"observation/image": image, "prompt": "original"}
    pending = worker.submit(payload)
    assert client.entered.wait(1.0)
    image[:] = 255
    payload["prompt"] = "changed"
    exposed_metadata = worker.server_metadata
    exposed_metadata["wire_units"] = "rad_grip01"
    client.handshake["model_horizon"] = 8
    assert worker.server_metadata == {"wire_units": "deg_mm", "model_horizon": 10}
    assert not np.any(client.requests[0].obs["observation/image"])
    assert client.requests[0].obs["prompt"] == "original"
    client.release.set()
    pending.result(1.0)


def test_real_provider_decodes_worker_reply(connection):
    worker, client, _ = connection
    client.response[:, :7] = 90.0
    client.response[:, 7] = 38.0
    provider = NeroOpenPIProvider(worker.submit, server_metadata=worker.server_metadata)
    observation = {
        "frames": {name: np.zeros((2, 3, 3), dtype=np.uint8) for name in ("cam_high", "cam_wrist")},
        "state": {"joint_position": np.r_[np.zeros(7), 0.5]},
    }
    pending = provider.submit(observation, "pick")
    client.release.set()
    actions = pending.result(1.0)
    assert np.allclose(actions[:, :7], np.pi / 2)
    assert np.allclose(actions[:, 7], 0.5)
    assert actions.flags.writeable is False


def test_transport_error_invalidates_connection_instead_of_retrying(connection):
    worker, client, _ = connection
    client.failure = OSError("offline connection dropped")
    pending = worker.submit({})
    client.release.set()
    with pytest.raises(RPentError) as raised:
        pending.result(1.0)
    assert raised.value.code is ErrorCode.POLICY_UNAVAILABLE
    client.failure = None
    with pytest.raises(RPentError) as raised:
        worker.submit({})
    assert raised.value.code is ErrorCode.POLICY_UNAVAILABLE
    assert len(client.requests) == 1


def test_stuck_worker_never_gets_replaced_on_the_same_connection(connection):
    worker, client, clock = connection
    pending = worker.submit({})
    assert client.entered.wait(1.0)
    clock.advance(31)
    with pytest.raises(TimeoutError):
        pending.result(0.1)
    clock.advance(30)
    with pytest.raises(RPentError) as raised:
        worker.submit({})
    assert raised.value.code is ErrorCode.POLICY_UNAVAILABLE
    client.release.set()
    with pytest.raises(RPentError) as raised:
        worker.submit({})
    assert raised.value.code is ErrorCode.POLICY_UNAVAILABLE
    assert len(client.requests) == 1


def test_completed_but_unpolled_reply_cannot_bypass_dispatcher_deadline(connection):
    worker, client, clock = connection
    pending = worker.submit({})
    client.release.set()
    assert worker._dispatcher.wait(1.0)
    clock.advance(31)
    with pytest.raises(TimeoutError):
        pending.result(0)


def test_close_is_bounded_and_wakes_waiter_without_remote_cancel_claim(connection):
    worker, client, _ = connection
    pending = worker.submit({})
    assert client.entered.wait(1.0)
    failures = []

    def wait():
        try:
            pending.result(10)
        except RPentError as exc:
            failures.append(exc)

    thread = threading.Thread(target=wait)
    thread.start()
    started = time.monotonic()
    worker.close()
    worker.close()
    assert time.monotonic() - started < 0.5
    thread.join(1.0)
    assert not thread.is_alive()
    assert failures[0].code is ErrorCode.INVALID_STATE
    assert not client.release.is_set()
    with pytest.raises(RPentError, match="closed"):
        worker.submit({})


@pytest.mark.parametrize("metadata", [
    {"wire_units": "rad_grip01", "model_horizon": 10},
    {"wire_units": "deg_mm", "model_horizon": 8},
])
def test_bad_handshake_rejects_before_any_inference(metadata):
    client = BlockingClient()
    client.handshake = metadata
    with pytest.raises(RPentError) as raised:
        NeroOpenPIWorker(client, FakeClock())
    assert raised.value.code is ErrorCode.SCHEMA_MISMATCH
    assert client.requests == []


def test_metadata_read_failure_cannot_become_a_legacy_warning():
    class BrokenMetadata(BlockingClient):
        def metadata(self):
            raise OSError("metadata read failed")

    client = BrokenMetadata()
    with pytest.raises(OSError, match="metadata read failed"):
        NeroOpenPIWorker(client, FakeClock())
    assert client.requests == []
