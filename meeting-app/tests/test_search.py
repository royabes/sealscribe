"""Full-text search over the meeting store (FTS5) — the searchable cross-meeting KB
(Stage 1 RAG). Indexes title + transcript + minutes + the structured record texts."""

from app.schemas import Decision, Meeting, Minutes, Risk
from app.store import MeetingStore


def _m(mid, title="m", transcript="", summary="", decisions=(), risks=()):
    return Meeting(id=mid, title=title, transcript=transcript, lines=[], num_speakers=0,
                   minutes=Minutes(summary=summary), decisions=list(decisions), risks=list(risks))


def test_search_finds_meeting_by_transcript():
    s = MeetingStore(":memory:")
    s.save(_m("m1", title="Migration review", transcript="we discussed the migration at length"))
    s.save(_m("m2", title="Budget", transcript="the spend is over by ten percent this quarter"))
    assert [r["meeting_id"] for r in s.search("migration")] == ["m1"]
    assert [r["meeting_id"] for r in s.search("spend")] == ["m2"]


def test_search_matches_decision_and_risk_text():
    s = MeetingStore(":memory:")
    s.save(_m("m1", transcript="routine talk",
              decisions=[Decision(id="d1", text="proceed with the cutover")],
              risks=[Risk(id="r1", text="possible data-loss risk")]))
    assert any(r["meeting_id"] == "m1" for r in s.search("cutover"))
    assert any(r["meeting_id"] == "m1" for r in s.search("data-loss"))


def test_search_returns_a_snippet():
    s = MeetingStore(":memory:")
    s.save(_m("m1", transcript="alpha beta gamma the budget overrun was discussed delta"))
    res = s.search("budget")
    assert res and "budget" in res[0]["snippet"].lower()


def test_resaving_updates_the_search_index():
    s = MeetingStore(":memory:")
    s.save(_m("m1", transcript="the alpha topic"))
    assert s.search("alpha")
    s.save(_m("m1", transcript="the beta topic"))   # same id, new content
    assert s.search("alpha") == []                   # stale content gone
    assert [r["meeting_id"] for r in s.search("beta")] == ["m1"]


def test_search_empty_or_punctuation_query_returns_empty():
    s = MeetingStore(":memory:")
    s.save(_m("m1", transcript="content here"))
    assert s.search("") == []
    assert s.search("   ") == []
    assert s.search("!!!") == []   # punctuation-only must not raise an FTS syntax error


# --- the /search endpoint (uses the conftest `client` fixture: stub mode + :memory: db) ---

def test_search_endpoint_finds_a_posted_meeting(client):
    mid = client.post("/meetings", files={"file": ("a.wav", b"123", "audio/wav")}).json()["id"]
    res = client.get("/search", params={"q": "agenda"}).json()   # stub transcript mentions "agenda"
    assert any(x["meeting_id"] == mid for x in res)


def test_search_endpoint_empty_query_returns_empty(client):
    assert client.get("/search", params={"q": ""}).json() == []


def test_reindex_backfills_meetings_saved_before_fts(tmp_path):
    """A meeting persisted before the FTS index existed gets reindexed on next open."""
    path = str(tmp_path / "m.db")
    s = MeetingStore(path)
    s.save(_m("m1", transcript="orphaned migration content"))
    s._conn.execute("DELETE FROM meetings_fts")   # simulate "saved before FTS existed"
    s._conn.commit()
    assert MeetingStore(path).search("migration")[0]["meeting_id"] == "m1"   # reopen → backfilled
