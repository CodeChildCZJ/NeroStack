"""Content-addressed, append-only Loom preservation backend."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Mapping, Any

from .errors import ErrorCode, RPentError
from .events import LoomEvent
from .serialization import to_jsonable


@dataclass(frozen=True)
class PreservedRecord:
    record_id: str
    event_id: str
    episode_id: str | None
    artifact_refs: tuple[str, ...]
    capability_revision: int
    code_revision: str
    policy_revision: str | None
    calibration_artifact_ids: tuple[str, ...]
    metadata: Mapping[str, Any]


class PreservationStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._events: dict[str, str] = {}
        self._records: dict[str, str] = {}
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch(exist_ok=True)
            self._load()

    def append_event(self, event: LoomEvent) -> str:
        return self._append("event", event.event_id, event)

    def preserve(self, record: PreservedRecord) -> str:
        with self._lock:
            if record.event_id not in self._events:
                raise RPentError(ErrorCode.INVALID_ARGUMENT, "preserved record references an unknown event")
        return self._append("record", record.record_id, record)

    def _append(self, kind: str, item_id: str, value: object) -> str:
        payload = to_jsonable(value)
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        table = self._events if kind == "event" else self._records
        with self._lock:
            existing = table.get(item_id)
            if existing is not None:
                if existing != digest:
                    raise RPentError(ErrorCode.DUPLICATE_REQUEST_CONFLICT, f"{kind} id has conflicting content")
                return digest
            if self.path is not None:
                envelope = {"kind": kind, "id": item_id, "sha256": digest, "payload": payload}
                with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(envelope, sort_keys=True, separators=(",", ":")) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            table[item_id] = digest
        return digest

    def _load(self) -> None:
        assert self.path is not None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            envelope = json.loads(line)
            raw = json.dumps(envelope["payload"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            digest = hashlib.sha256(raw).hexdigest()
            if digest != envelope["sha256"]:
                raise RPentError(ErrorCode.INTERNAL, "preservation log checksum mismatch")
            table = self._events if envelope["kind"] == "event" else self._records
            existing = table.get(envelope["id"])
            if existing is not None and existing != digest:
                raise RPentError(ErrorCode.DUPLICATE_REQUEST_CONFLICT, "preservation log id conflict")
            table[envelope["id"]] = digest
