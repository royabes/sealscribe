"""Knowledge graph (nodes/edges) built deterministically from the structured records.
Gives the unified, cross-type entity view the per-table registries can't ('everything
this owner owns'). Pure SQL, no graph DB. Owners are PLACEHOLDERS post-redaction-at-rest,
so PERSON nodes are meeting-scoped (PERSON:<mid>:<placeholder>) — never a real name; stable
cross-meeting identity is a later increment."""

from app.schemas import Action, Decision, Meeting, Minutes, Risk
from app.store import MeetingStore


def _m(mid, *, decisions=(), actions=(), risks=()):
    return Meeting(id=mid, transcript="t", lines=[], num_speakers=0, minutes=Minutes(summary="s"),
                   decisions=list(decisions), actions=list(actions), risks=list(risks))


def test_entity_owned_aggregates_record_types_within_a_meeting():
    s = MeetingStore(":memory:")
    s.save(_m("m1", decisions=[Decision(id="d1", text="migration", owner="<PERSON_1>")],
                    actions=[Action(id="a1", text="cutover", owner="<PERSON_1>")],
                    risks=[Risk(id="r1", text="data-loss risk", owner="<PERSON_1>")]))
    owned = s.entity_owned("PERSON:m1:<PERSON_1>")
    assert {o["key"] for o in owned} == {"DECISION:d1", "ACTION:a1", "RISK:r1"}   # all types


def test_list_entities_returns_meeting_scoped_people():
    s = MeetingStore(":memory:")
    s.save(_m("m1", actions=[Action(id="a1", text="x", owner="<PERSON_2>")]))
    ents = s.list_entities("PERSON")
    assert any(e["display"] == "<PERSON_2>" for e in ents)
    assert all(e["key"].startswith("PERSON:m1:") for e in ents)   # meeting-scoped, never a name


def test_records_without_owner_create_no_ownership_edge():
    s = MeetingStore(":memory:")
    s.save(_m("m1", decisions=[Decision(id="d1", text="unowned decision")]))
    assert s.entity_owned("PERSON:m1:nobody") == []
    assert s.list_entities("PERSON") == []


def test_resave_rebuilds_edges():
    s = MeetingStore(":memory:")
    s.save(_m("m1", actions=[Action(id="a1", text="x", owner="<PERSON_1>")]))
    assert s.entity_owned("PERSON:m1:<PERSON_1>")
    s.save(_m("m1", actions=[]))                       # re-save with the owner gone
    assert s.entity_owned("PERSON:m1:<PERSON_1>") == []


def test_reindex_backfills_graph_for_meetings_saved_before_it(tmp_path):
    path = str(tmp_path / "m.db")
    s = MeetingStore(path)
    s.save(_m("m1", actions=[Action(id="a1", text="x", owner="<PERSON_1>")]))
    s._conn.execute("DELETE FROM edges"); s._conn.execute("DELETE FROM nodes")  # simulate pre-graph
    s._conn.commit()
    assert MeetingStore(path).entity_owned("PERSON:m1:<PERSON_1>")   # reopen → graph backfilled


# --- the /entities + /entity endpoints (conftest `client`: stub mode + :memory: db) ---

def test_entity_endpoints(client):
    client.app.state.store.save(_m("m1", actions=[Action(id="a1", text="confirm", owner="<PERSON_1>")]))
    ents = client.get("/entities").json()
    assert any(e["key"] == "PERSON:m1:<PERSON_1>" for e in ents)
    owned = client.get("/entity", params={"key": "PERSON:m1:<PERSON_1>"}).json()
    assert [o["key"] for o in owned] == ["ACTION:a1"]
