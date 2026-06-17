"""On-prem mapping store: holds the placeholder->PII map server-side, keyed by an
opaque mapping_id. The map is PII and never leaves the box."""

from app.redaction.store import RedactionStore


def test_put_returns_opaque_id_and_get_round_trips():
    s = RedactionStore()
    mid = s.put({"<PERSON_1>": "Maria"})
    assert isinstance(mid, str) and mid.startswith("rdx_")
    assert s.get(mid) == {"<PERSON_1>": "Maria"}


def test_unknown_id_returns_none():
    assert RedactionStore().get("rdx_nope") is None


def test_expired_mapping_is_dropped():
    s = RedactionStore(ttl_seconds=0)  # immediately stale
    mid = s.put({"<PERSON_1>": "Maria"})
    assert s.get(mid) is None  # TTL elapsed → gone (never serve stale PII)


def test_ids_are_unique():
    s = RedactionStore()
    ids = {s.put({"a": "b"}) for _ in range(50)}
    assert len(ids) == 50
