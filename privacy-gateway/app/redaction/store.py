"""On-prem store for reversible-redaction mappings.

The mapping (placeholder → real PII value) is itself PII, so it stays server-side
keyed by an opaque ``mapping_id``; only the id (never the mapping) is returned to
clients. v1 is a thread-safe in-memory store with a TTL (the gateway runs a single
uvicorn worker — SPEECH_WORKERS=1 — so this is shared correctly; an encrypted
shared store is a fast-follow for multi-worker deployments).
"""

import threading
import time
import uuid


class RedactionStore:
    def __init__(self, ttl_seconds: int = 3600):
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._data: dict[str, tuple[dict, float]] = {}

    def put(self, mapping: dict) -> str:
        mid = "rdx_" + uuid.uuid4().hex
        with self._lock:
            self._data[mid] = (dict(mapping), time.monotonic() + self._ttl)
        return mid

    def get(self, mapping_id: str) -> dict | None:
        with self._lock:
            item = self._data.get(mapping_id)
            if item is None:
                return None
            mapping, expires_at = item
            if time.monotonic() >= expires_at:
                self._data.pop(mapping_id, None)  # never serve stale PII
                return None
            return dict(mapping)

    def purge_expired(self) -> int:
        now = time.monotonic()
        with self._lock:
            stale = [k for k, (_, exp) in self._data.items() if now >= exp]
            for k in stale:
                self._data.pop(k, None)
        return len(stale)
