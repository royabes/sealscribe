"""User-editable redaction dictionary — file-backed, seeded with an example
gazetteer. meeting-app owns this policy; `to_custom_terms()` produces the wire form
passed to the platform's POST /v1/redact `custom_terms` (the engine stays stateless).
"""

from __future__ import annotations  # the list() method shadows builtin list in annotations

import json
import threading
import uuid
from pathlib import Path

_DEFAULTS = {"type": "CUSTOM", "aliases": [], "match_mode": "phrase",
             "case_sensitive": False, "enabled": True, "score": 1.0}
# fields the platform matcher understands (CustomTermIn)
_WIRE = ("canonical", "type", "aliases", "match_mode", "case_sensitive", "score", "group")


class DictionaryStore:
    def __init__(self, path, seed_path=None):
        self.path = Path(path)
        self._lock = threading.Lock()
        if not self.path.exists():
            seed = []
            if seed_path and Path(seed_path).exists():
                seed = json.loads(Path(seed_path).read_text())
            self._write([self._normalize(e) for e in seed])

    # --- persistence ---
    def _read(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _write(self, entries: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(entries, ensure_ascii=False, indent=2))

    def _normalize(self, e: dict) -> dict:
        out = {**_DEFAULTS, **e}
        out.setdefault("id", uuid.uuid4().hex)
        out["aliases"] = list(out.get("aliases") or [])
        return out

    # --- CRUD ---
    def list(self) -> list[dict]:
        return self._read()

    def get(self, entry_id: str) -> dict | None:
        return next((e for e in self._read() if e["id"] == entry_id), None)

    def add(self, entry: dict) -> dict:
        with self._lock:
            entries = self._read()
            new = self._normalize({k: v for k, v in entry.items() if k != "id"})
            entries.append(new)
            self._write(entries)
        return new

    def update(self, entry_id: str, fields: dict) -> dict | None:
        with self._lock:
            entries = self._read()
            for e in entries:
                if e["id"] == entry_id:
                    e.update({k: v for k, v in fields.items() if k != "id"})
                    self._write(entries)
                    return e
        return None

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            entries = self._read()
            kept = [e for e in entries if e["id"] != entry_id]
            if len(kept) == len(entries):
                return False
            self._write(kept)
            return True

    # --- wire form for the platform redactor ---
    def to_custom_terms(self) -> list[dict]:
        return [
            {k: e[k] for k in _WIRE if k in e}
            for e in self._read()
            if e.get("enabled", True)
        ]
