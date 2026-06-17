"""Structured meeting records — decisions / actions / risks with owner/due/supersedes +
group-keyed entity refs. The graph/registries are built from THESE (no LLM re-extraction).
Here we only assert the data model exists and survives the SQLite round-trip; the
extraction that populates them is a separate step."""

from app.schemas import Action, Decision, EntityRef, Meeting, Minutes, Risk
from app.store import MeetingStore


def _structured_meeting():
    return Meeting(
        id="m1", title="Project review", transcript="t", lines=[], num_speakers=2,
        minutes=Minutes(summary="s", action_items=["legacy bare action"]),
        entities=[EntityRef(key="PERSON:maria-santos", label="PERSON", display="Maria Santos")],
        decisions=[Decision(id="d1", text="Use the v2 API", owner="PERSON:maria-santos",
                            due="2026-06-20", done_criterion="migration run signed off",
                            status="decided", evidence_line=3)],
        actions=[Action(id="a1", text="Check downtime root cause", owner="PERSON:juan-dela-cruz",
                        due="2026-06-18", status="open")],
        risks=[Risk(id="r1", text="Data-loss risk next phase", severity="high",
                    owner="PERSON:maria-santos", mitigation="confirm go/no-go gate")],
    )


def test_structured_records_roundtrip_through_store():
    s = MeetingStore(":memory:")
    s.save(_structured_meeting())
    got = s.get("m1")

    assert got.decisions[0].owner == "PERSON:maria-santos"
    assert got.decisions[0].due == "2026-06-20"
    assert got.decisions[0].status == "decided"
    assert got.actions[0].text == "Check downtime root cause"
    assert got.risks[0].severity == "high"
    assert got.entities[0].display == "Maria Santos"
    # legacy bare action_items still carried for back-compat
    assert got.minutes.action_items == ["legacy bare action"]


def test_decision_supersedes_is_optional_and_defaults_empty():
    d = Decision(id="d2", text="Revised migration plan", supersedes="d1")
    assert d.supersedes == "d1"
    assert d.status == "open"          # sensible default
    m = Meeting(id="m2", transcript="", lines=[], num_speakers=0, minutes=Minutes(summary=""))
    assert m.decisions == [] and m.actions == [] and m.risks == [] and m.entities == []


def test_legacy_meeting_json_still_loads(tmp_path):
    """A Meeting persisted before the structured fields existed must still deserialize
    (forward-compatible: new fields default to empty)."""
    legacy = '{"id":"old","title":null,"transcript":"hi","lines":[],"num_speakers":0,' \
             '"minutes":{"summary":"s","action_items":[]},"stub":false,' \
             '"diarization_available":true,"redaction":null}'
    m = Meeting.model_validate_json(legacy)
    assert m.id == "old" and m.decisions == [] and m.risks == []
