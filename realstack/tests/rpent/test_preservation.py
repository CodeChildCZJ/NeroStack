from dataclasses import replace

import pytest

from realstack.rpent.errors import ErrorCode, RPentError
from realstack.rpent.events import EventType, LoomEvent
from realstack.rpent.preservation import PreservedRecord, PreservationStore


def test_preservation_is_persistent_content_addressed_and_conflict_detecting(tmp_path):
    path = tmp_path / "loom.jsonl"
    store = PreservationStore(path)
    event = LoomEvent(EventType.EPISODE_STARTED, 1.0, "episode", {"x": 1}, event_id="event")
    digest = store.append_event(event)
    assert store.append_event(event) == digest
    with pytest.raises(RPentError) as raised:
        store.append_event(replace(event, payload={"x": 2}))
    assert raised.value.code is ErrorCode.DUPLICATE_REQUEST_CONFLICT
    record = PreservedRecord("record", "event", "episode", (), 1, "code", "policy", (), {})
    store.preserve(record)
    reloaded = PreservationStore(path)
    assert reloaded.append_event(event) == digest


def test_preservation_requires_existing_event_reference():
    store = PreservationStore()
    record = PreservedRecord("record", "missing", None, (), 1, "code", None, (), {})
    with pytest.raises(RPentError):
        store.preserve(record)
