"""SQLite-backed MeetingStore — meetings persist across process restarts (the M3
'swap the in-memory store for SQLite' step, and the foundation for memory/RAG/graph)."""

from app.schemas import Meeting, Minutes
from app.store import MeetingStore


def _meeting(mid, title="m"):
    return Meeting(id=mid, title=title, transcript="hello", lines=[],
                   num_speakers=0, minutes=Minutes(summary="the summary"))


def test_save_get_roundtrip():
    s = MeetingStore(":memory:")
    s.save(_meeting("a1"))
    got = s.get("a1")
    assert got is not None
    assert got.id == "a1"
    assert got.minutes.summary == "the summary"


def test_get_missing_returns_none():
    assert MeetingStore(":memory:").get("nope") is None


def test_list_returns_all_saved():
    s = MeetingStore(":memory:")
    s.save(_meeting("a"))
    s.save(_meeting("b"))
    assert {m.id for m in s.list()} == {"a", "b"}


def test_persists_to_file_across_instances(tmp_path):
    path = str(tmp_path / "meetings.db")
    MeetingStore(path).save(_meeting("x", title="kept"))
    # a brand-new store on the same file must see the saved meeting (durable persistence)
    reopened = MeetingStore(path)
    got = reopened.get("x")
    assert got is not None and got.title == "kept"


def test_creates_parent_dir(tmp_path):
    path = str(tmp_path / "nested" / "dir" / "meetings.db")
    MeetingStore(path).save(_meeting("y"))
    assert MeetingStore(path).get("y") is not None
