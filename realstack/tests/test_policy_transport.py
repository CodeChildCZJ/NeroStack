import os

import numpy as np
import pytest

from realstack.core.errors import ContractError, PolicyError
from realstack.core.types import ActionChunk, InferRequest
from realstack.policy import transport
from realstack.policy.executors.sync import SyncExecutor
from realstack.policy.fake_client import FakePolicyClient
from realstack.policy.probe import check_server


def test_ensure_no_proxy_appends_once(monkeypatch):
    monkeypatch.setenv("no_proxy", "")  # 先登记两个名字, teardown 才会还原 (Windows 下二者同名)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "localhost")
    transport.ensure_no_proxy("127.0.0.1")
    transport.ensure_no_proxy("127.0.0.1")
    assert os.environ["NO_PROXY"] == "localhost,127.0.0.1"
    assert os.environ["no_proxy"] == "localhost,127.0.0.1"


class _Ctr:
    name = "ctr"


def test_probe_short_chunk():
    c = FakePolicyClient([np.zeros((8, 8), np.float32)])
    with pytest.raises(ContractError, match=r"8.*10"):
        check_server(c, _Ctr(), {}, 10, 8)


def test_probe_ok_and_dim():
    c = FakePolicyClient([np.zeros((10, 8), np.float32)])
    r = check_server(c, _Ctr(), {}, 8, 8)
    assert r["chunk_len"] == 10 and r["action_dim"] == 8 and r["metadata"] == {}
    with pytest.raises(ContractError, match="32"):
        check_server(c, _Ctr(), {}, 8, 32)


def test_sync_rejects_short_chunk():
    with pytest.raises(PolicyError):
        SyncExecutor(10).submit(ActionChunk(0, np.zeros((8, 8), np.float32), 0, 0, 0.0, 0.0))


def test_ws_client(monkeypatch):
    seen = {}

    class FakeWs:
        shape = (3, 2)

        def __init__(self, host, port):
            seen["addr"] = (host, port)

        def infer(self, p):
            seen["p"] = p
            return {"actions": np.zeros(self.shape, np.float32)}

        def get_server_metadata(self):
            return {"a": 1}

    monkeypatch.setattr(transport.websocket_client_policy, "WebsocketClientPolicy", FakeWs)
    monkeypatch.setenv("NO_PROXY", "")
    cl = transport.OpenpiWsClient("1.2.3.4", 9)
    out = cl.infer(InferRequest({"x": 1}, 0, {"k": 2}))
    assert out.shape == (3, 2) and seen["p"] == {"x": 1, "conditioning": {"k": 2}}
    cl.infer(InferRequest({"x": 1}, 0))
    assert "conditioning" not in seen["p"] and cl.metadata() == {"a": 1}
    cl._policy.shape = (5,)
    with pytest.raises(PolicyError):
        cl.infer(InferRequest({}, 0))
    assert "openpi_ws" in transport.transport_registry._items


class _MetaClient(FakePolicyClient):
    def __init__(self, meta):
        super().__init__([np.zeros((10, 8), np.float32)])
        self._meta = meta

    def metadata(self):
        return self._meta


class _B8:
    name = "agilex_b8"
    wire_units = "deg_mm"


def test_probe_wire_units_mismatch_rejects():
    """D26: serve=False 起的服务 (rad + [0,1]) 握手即拒绝, 不让 rad 被当 deg 下发。"""
    with pytest.raises(ContractError, match="wire_units"):
        check_server(_MetaClient({"wire_units": "rad_grip01", "config_name": "pi05_nero_b3_ref"}), _B8(), {}, 8, 8)


def test_probe_wire_units_match_and_legacy_rejected():
    r = check_server(_MetaClient({"wire_units": "deg_mm"}), _B8(), {}, 8, 8)
    assert r["wire_units"] == "deg_mm" and "wire_units_warning" not in r
    with pytest.raises(ContractError, match="没有声明 wire_units"):                 # D27 严格: 旧服务不声明 -> 拒绝
        check_server(_MetaClient({"reset_pose": [0]}), _B8(), {}, 8, 8)
    with pytest.raises(ContractError, match="没有声明 wire_units"):                 # metadata 取不到同样拒绝
        check_server(_MetaClient(None), _B8(), {}, 8, 8)
    r = check_server(_MetaClient({"wire_units": "rad_grip01"}), _Ctr(), {}, 8, 8)  # 契约不声明 -> 不校验
    assert r["wire_units"] == "rad_grip01"


def test_agilex_b8_declares_deg_mm():
    from realstack.perception.contracts.agilex_b8 import AgilexB8Contract
    assert AgilexB8Contract.wire_units == "deg_mm"
