"""Meeting store — SQLite-backed, durable.

Replaces the M0 in-memory dict. Each meeting is persisted as its full JSON plus a few
indexed columns; this is the foundation the cross-meeting memory / RAG / knowledge-graph
layers build on (registries + FTS + vectors land in the same data/meetings.db later).

`:memory:` (or empty) gives an ephemeral DB — used by tests; production passes a file path.
"""

from __future__ import annotations  # the list() method below shadows builtin list in annotations

import re
import sqlite3
import threading
import time
from pathlib import Path

from app import crypto
from app.schemas import Meeting


def _searchable_text(m: Meeting) -> str:
    """The text blob indexed for full-text search: transcript + minutes + record texts."""
    parts = [m.transcript or "", m.minutes.summary or "", *(m.minutes.action_items or [])]
    parts += [d.text for d in m.decisions] + [a.text for a in m.actions] + [r.text for r in m.risks]
    return "\n".join(p for p in parts if p)


def _fts_match(query: str) -> str:
    """Turn free-form user input into a safe FTS5 MATCH expression: quote each alnum token
    (implicit AND), dropping punctuation/operators so a stray '!!!' can't be a syntax error."""
    return " ".join(f'"{t}"' for t in re.findall(r"\w+", query or ""))


def _restore_text(text: str, mapping: dict) -> str:
    """Re-insert real values for known placeholders. Longest placeholder first so <X_10> is
    replaced before <X_1>. Unknown placeholders stay as-is (fail-closed: never a wrong name)."""
    if not text or not mapping:
        return text
    for ph in sorted(mapping, key=len, reverse=True):
        text = text.replace(ph, mapping[ph])
    return text


def _restore_obj(obj, mapping):
    """Restore every string value in a nested dict/list (operating on PARSED values, not the
    JSON string, so a name containing a quote can't corrupt the structure)."""
    if isinstance(obj, str):
        return _restore_text(obj, mapping)
    if isinstance(obj, list):
        return [_restore_obj(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _restore_obj(v, mapping) for k, v in obj.items()}
    return obj


def _name_snippet(text: str, value: str, pad: int = 40) -> str:
    """A short context window around `value` in `text` (for name-lane search hits)."""
    i = (text or "").lower().find(value.lower())
    if i < 0:
        return value
    start, end = max(0, i - pad), min(len(text), i + len(value) + pad)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meetings(
    id          TEXT PRIMARY KEY,
    title       TEXT,
    created_at  REAL NOT NULL,
    data        TEXT NOT NULL          -- full Meeting JSON (source of truth in the DB)
);
CREATE INDEX IF NOT EXISTS idx_meetings_created ON meetings(created_at DESC);

-- Cross-meeting registries (queryable views over the structured records). Owner/keys are
-- placeholder-safe; rows hold redacted text. Rewritten for a meeting on every save.
CREATE TABLE IF NOT EXISTS decisions(
    id TEXT PRIMARY KEY, meeting_id TEXT, text TEXT, owner TEXT, due TEXT,
    done_criterion TEXT, supersedes TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS actions(
    id TEXT PRIMARY KEY, meeting_id TEXT, text TEXT, owner TEXT, due TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS risks(
    id TEXT PRIMARY KEY, meeting_id TEXT, text TEXT, severity TEXT, owner TEXT, mitigation TEXT
);
CREATE INDEX IF NOT EXISTS idx_actions_owner ON actions(owner);
CREATE INDEX IF NOT EXISTS idx_decisions_owner ON decisions(owner);
CREATE INDEX IF NOT EXISTS idx_decisions_supersedes ON decisions(supersedes);

-- Full-text search (Stage 1 RAG). Standalone FTS5 over the searchable text per meeting;
-- rewritten on every save. meeting_id is UNINDEXED (a stored column, not a search field).
CREATE VIRTUAL TABLE IF NOT EXISTS meetings_fts USING fts5(
    meeting_id UNINDEXED, title, content, tokenize='porter unicode61'
);

-- Knowledge graph, built deterministically from the structured records. nodes are shared
-- (a PERSON spans meetings); edges are rewritten per meeting on save.
CREATE TABLE IF NOT EXISTS nodes(key TEXT PRIMARY KEY, label TEXT, display TEXT);
CREATE TABLE IF NOT EXISTS edges(src TEXT, rel TEXT, dst TEXT, meeting_id TEXT);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
CREATE INDEX IF NOT EXISTS idx_edges_meeting ON edges(meeting_id);

-- Redacted-at-rest: the per-meeting placeholder→value map, AES-256-GCM sealed (the only
-- sensitive object at rest). Written inside save()'s transaction so meeting + map are atomic.
CREATE TABLE IF NOT EXISTS mappings(
    meeting_id TEXT PRIMARY KEY, nonce BLOB NOT NULL, ciphertext BLOB NOT NULL, created_at REAL NOT NULL
);
"""




class MeetingStore:
    def __init__(self, db_path: str | None = None, key: bytes | None = None):
        self._key = key   # AES-256-GCM key for the per-meeting mapping (None → mappings disabled)
        self._path = db_path or ":memory:"
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI may touch the store from worker threads; all
        # access is serialized by _lock below (SQLite connections aren't thread-safe).
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        self._reindex_missing()

    def _reindex_missing(self) -> None:
        """Backfill the FTS index AND the graph for any meeting missing from either (e.g.
        saved before those layers existed) — so an old DB becomes searchable + graphed."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM meetings WHERE id NOT IN (SELECT meeting_id FROM meetings_fts) "
                "OR ('MEETING:' || id) NOT IN (SELECT key FROM nodes WHERE label = 'MEETING')"
            ).fetchall()
            for (data,) in rows:
                m = Meeting.model_validate_json(data)
                self._conn.execute("DELETE FROM meetings_fts WHERE meeting_id = ?", (m.id,))
                self._conn.execute(
                    "INSERT INTO meetings_fts(meeting_id, title, content) VALUES (?,?,?)",
                    (m.id, m.title or "", _searchable_text(m)),
                )
                self._populate_graph(self._conn, m)
            if rows:
                self._conn.commit()

    def save(self, meeting: Meeting, mapping: dict | None = None) -> Meeting:
        with self._lock:
            c = self._conn
            c.execute(
                "INSERT OR REPLACE INTO meetings(id, title, created_at, data) VALUES (?,?,?,?)",
                (meeting.id, meeting.title, time.time(), meeting.model_dump_json()),
            )
            # Seal the per-meeting redaction map (atomic with the meeting row).
            if mapping:
                if not self._key:
                    raise RuntimeError("a redaction mapping was supplied but no encryption key is set")
                nonce, ct = crypto.seal(self._key, meeting.id, mapping)
                c.execute(
                    "INSERT OR REPLACE INTO mappings(meeting_id, nonce, ciphertext, created_at) "
                    "VALUES (?,?,?,?)", (meeting.id, nonce, ct, time.time()),
                )
            # Rewrite this meeting's registry rows (idempotent on re-save).
            mid = meeting.id
            for tbl in ("decisions", "actions", "risks"):
                c.execute(f"DELETE FROM {tbl} WHERE meeting_id = ?", (mid,))
            c.executemany(
                "INSERT OR REPLACE INTO decisions(id, meeting_id, text, owner, due, "
                "done_criterion, supersedes, status) VALUES (?,?,?,?,?,?,?,?)",
                [(d.id, mid, d.text, d.owner, d.due, d.done_criterion, d.supersedes, d.status)
                 for d in meeting.decisions],
            )
            c.executemany(
                "INSERT OR REPLACE INTO actions(id, meeting_id, text, owner, due, status) "
                "VALUES (?,?,?,?,?,?)",
                [(a.id, mid, a.text, a.owner, a.due, a.status) for a in meeting.actions],
            )
            c.executemany(
                "INSERT OR REPLACE INTO risks(id, meeting_id, text, severity, owner, mitigation) "
                "VALUES (?,?,?,?,?,?)",
                [(r.id, mid, r.text, r.severity, r.owner, r.mitigation) for r in meeting.risks],
            )
            # Full-text index (rewritten for this meeting).
            c.execute("DELETE FROM meetings_fts WHERE meeting_id = ?", (mid,))
            c.execute(
                "INSERT INTO meetings_fts(meeting_id, title, content) VALUES (?,?,?)",
                (mid, meeting.title or "", _searchable_text(meeting)),
            )
            self._populate_graph(c, meeting)
            c.commit()
        return meeting

    @staticmethod
    def _populate_graph(c, m: Meeting) -> None:
        """Build the knowledge graph for one meeting: a MEETING node + a node per record,
        edges MEETING→record and record→OWNED_BY→PERSON. Edges are rewritten per meeting;
        shared nodes (people) are upserted. Orphan record nodes after a re-save are harmless
        (queries traverse edges)."""
        mid = m.id
        c.execute("DELETE FROM edges WHERE meeting_id = ?", (mid,))
        mkey = f"MEETING:{mid}"
        c.execute("INSERT OR REPLACE INTO nodes(key, label, display) VALUES (?,?,?)",
                  (mkey, "MEETING", m.title or mid))

        def add(label, rid, text, owner, rel):
            rkey = f"{label}:{rid}"
            c.execute("INSERT OR REPLACE INTO nodes(key, label, display) VALUES (?,?,?)",
                      (rkey, label, (text or "")[:120]))
            c.execute("INSERT INTO edges(src, rel, dst, meeting_id) VALUES (?,?,?,?)",
                      (mkey, rel, rkey, mid))
            if owner and owner.strip():
                # Meeting-scoped key on the placeholder (e.g. PERSON:<mid>:<PERSON_1>) — never a
                # real name. display is the placeholder; restore happens at read time. Stable
                # cross-meeting identity (same person across meetings) is a later increment.
                pkey = f"PERSON:{mid}:{owner.strip()}"
                c.execute("INSERT OR REPLACE INTO nodes(key, label, display) VALUES (?,?,?)",
                          (pkey, "PERSON", owner.strip()))
                c.execute("INSERT INTO edges(src, rel, dst, meeting_id) VALUES (?,?,?,?)",
                          (rkey, "OWNED_BY", pkey, mid))

        for d in m.decisions:
            add("DECISION", d.id, d.text, d.owner, "DECIDED")
        for a in m.actions:
            add("ACTION", a.id, a.text, a.owner, "HAS_ACTION")
        for r in m.risks:
            add("RISK", r.id, r.text, r.owner, "HAS_RISK")

    def _restore_meeting(self, meeting: Meeting) -> Meeting:
        """Restore real values at the read edge from the meeting's decrypted map; the stored
        row stays redacted. Fail-closed: no/undecryptable map → placeholders unchanged."""
        mapping = self.get_mapping(meeting.id)
        if not mapping:
            return meeting
        return Meeting.model_validate(_restore_obj(meeting.model_dump(), mapping))

    def get(self, meeting_id: str, restore: bool = True) -> Meeting | None:
        """`restore=False` returns the STORED redacted form (placeholders) — the PII-free
        view, covering every field, for the UI toggle + export."""
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM meetings WHERE id = ?", (meeting_id,)
            ).fetchone()
        if not row:
            return None
        meeting = Meeting.model_validate_json(row[0])
        return self._restore_meeting(meeting) if restore else meeting

    def list(self, restore: bool = True) -> list[Meeting]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT data FROM meetings ORDER BY created_at DESC, id"
            ).fetchall()
        meetings = [Meeting.model_validate_json(r[0]) for r in rows]
        return [self._restore_meeting(m) for m in meetings] if restore else meetings

    # --- cross-meeting registries (queryable views over the structured records) ---

    @staticmethod
    def _rows(cur) -> list[dict]:
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def _restore_rows(self, rows: list[dict]) -> list[dict]:
        """Restore string fields in registry rows from each row's meeting map (fail-closed)."""
        for r in rows:
            mp = self.get_mapping(r.get("meeting_id"))
            if mp:
                for k, v in r.items():
                    if isinstance(v, str):
                        r[k] = _restore_text(v, mp)
        return rows

    def open_actions(self, owner: str | None = None) -> list[dict]:
        """Open actions across all meetings, optionally for one owner key."""
        sql = "SELECT id, meeting_id, text, owner, due, status FROM actions WHERE status='open'"
        args: tuple = ()
        if owner is not None:
            sql += " AND owner = ?"
            args = (owner,)
        with self._lock:
            rows = self._rows(self._conn.execute(sql, args))
        return self._restore_rows(rows)

    def all_decisions(self, owner: str | None = None) -> list[dict]:
        sql = "SELECT id, meeting_id, text, owner, due, status, supersedes FROM decisions"
        args: tuple = ()
        if owner is not None:
            sql += " WHERE owner = ?"
            args = (owner,)
        with self._lock:
            rows = self._rows(self._conn.execute(sql, args))
        return self._restore_rows(rows)

    def all_risks(self) -> list[dict]:
        with self._lock:
            rows = self._rows(self._conn.execute(
                "SELECT id, meeting_id, text, severity, owner, mitigation FROM risks"))
        return self._restore_rows(rows)

    def get_mapping(self, meeting_id: str) -> dict:
        """Decrypt a meeting's placeholder→value map. FAIL-CLOSED: missing row / wrong key /
        tampered or swapped ciphertext (AAD mismatch) → {} (never a wrong or cross-meeting name)."""
        if not self._key:
            return {}
        with self._lock:
            row = self._conn.execute(
                "SELECT nonce, ciphertext FROM mappings WHERE meeting_id = ?", (meeting_id,)
            ).fetchone()
        if not row:
            return {}
        return crypto.unseal(self._key, meeting_id, row[0], row[1])

    # --- knowledge graph queries ---

    def entity_owned(self, entity_key: str) -> list[dict]:
        """Every record (decision/action/risk) an entity owns, across all meetings —
        display restored at the read edge from each row's meeting map (fail-closed)."""
        with self._lock:
            rows = self._rows(self._conn.execute(
                "SELECT n.key, n.label, n.display, e.meeting_id "
                "FROM edges e JOIN nodes n ON n.key = e.src "
                "WHERE e.dst = ? AND e.rel = 'OWNED_BY'", (entity_key,)))
        for r in rows:
            r["display"] = _restore_text(r["display"], self.get_mapping(r["meeting_id"]))
        return rows

    def list_entities(self, label: str = "PERSON") -> list[dict]:
        """Entities of a type that have at least one edge (excludes orphans) — display
        restored from the entity's meeting map (key = LABEL:<meeting_id>:<placeholder>)."""
        with self._lock:
            rows = self._rows(self._conn.execute(
                "SELECT DISTINCT n.key, n.display FROM nodes n JOIN edges e ON e.dst = n.key "
                "WHERE n.label = ?", (label,)))
        for r in rows:
            parts = r["key"].split(":")
            if len(parts) >= 3:
                r["display"] = _restore_text(r["display"], self.get_mapping(parts[1]))
        return rows

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Search meetings. The FTS index holds only placeholders (redacted-at-rest), so:
        (1) FTS over the redacted text for non-name terms; (2) a NAME lane — scan each
        meeting's decrypted map for a value matching the query (the value→meeting reverse
        index is PII and is built transiently, never persisted). Result titles/snippets are
        restored at the edge. Returns [{meeting_id, title, snippet}]."""
        q_tokens = [t.lower() for t in re.findall(r"\w+", query or "")]
        if not q_tokens:
            return []
        results: dict[str, dict] = {}

        match = _fts_match(query)
        with self._lock:
            for r in self._rows(self._conn.execute(
                "SELECT meeting_id, title, snippet(meetings_fts, 2, '[', ']', '…', 12) AS snippet "
                "FROM meetings_fts WHERE meetings_fts MATCH ? ORDER BY rank LIMIT ?",
                (match, limit * 2),
            )):
                results[r["meeting_id"]] = r

        # Name lane: a meeting matches if a decrypted map value contains all query tokens.
        if self._key:
            with self._lock:
                rows = self._conn.execute("SELECT id, data FROM meetings").fetchall()
            for mid, data in rows:
                if mid in results:
                    continue
                mp = self.get_mapping(mid)
                val = next((v for v in mp.values() if all(t in v.lower() for t in q_tokens)), None) if mp else None
                if val:
                    m = Meeting.model_validate_json(data)
                    results[mid] = {"meeting_id": mid, "title": m.title or "",
                                    "snippet": _name_snippet(_restore_text(m.transcript, mp), val)}

        out = []
        for r in results.values():
            mp = self.get_mapping(r["meeting_id"])
            if mp:
                r["title"] = _restore_text(r["title"], mp)
                r["snippet"] = _restore_text(r["snippet"], mp)
            out.append(r)
        return out[:limit]

    def decision_lineage(self, decision_id: str) -> list[dict]:
        """The supersession chain from `decision_id` back through what it replaced —
        a recursive CTE over `supersedes` (the cheapest knowledge-graph flagship feature)."""
        sql = """
        WITH RECURSIVE chain(id, text, owner, due, supersedes, status, depth) AS (
            SELECT id, text, owner, due, supersedes, status, 0 FROM decisions WHERE id = ?
            UNION ALL
            SELECT d.id, d.text, d.owner, d.due, d.supersedes, d.status, chain.depth + 1
            FROM decisions d JOIN chain ON d.id = chain.supersedes
            WHERE chain.depth < 100
        )
        SELECT id, text, owner, due, supersedes, status FROM chain ORDER BY depth
        """
        with self._lock:
            return self._rows(self._conn.execute(sql, (decision_id,)))
