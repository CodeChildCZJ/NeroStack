import numpy as np
import pytest
from openpi_client.action_chunk_broker import ActionChunkBroker
from openpi_client.base_policy import BasePolicy

from realstack.core.types import ActionChunk
from realstack.policy.executors.sync import SyncExecutor


class ListPolicy(BasePolicy):
    def __init__(self, chunks):
        self._it = iter(chunks)

    def infer(self, obs):
        return {"actions": next(self._it)}


@pytest.mark.parametrize("H", [8, 10])
def test_sync_executor_matches_action_chunk_broker(H):
    chunks = [np.arange(k * 100, k * 100 + 10 * 8, dtype=np.float32).reshape(10, 8) for k in range(5)]
    broker = ActionChunkBroker(policy=ListPolicy(chunks), action_horizon=H)
    ex, fake, out_new, out_old = SyncExecutor(H), iter(chunks), [], []
    for tick in range(3 * H + 2):
        out_old.append(broker.infer({})["actions"])
        if ex.wants_request(tick):
            ex.submit(ActionChunk(tick, next(fake), tick, tick, 0.0, 0.0))
        out_new.append(ex.step_for(tick).action)
    np.testing.assert_array_equal(np.stack(out_new), np.stack(out_old))
