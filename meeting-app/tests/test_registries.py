"""Cross-meeting registries — decisions / actions / risks persisted to queryable tables
so accountability survives across meetings. Pure SQL over the same SQLite DB; the first
flagship feature (decision lineage) is a recursive CTE over `supersedes`."""

from app.schemas import Action, Decision, Meeting, Minutes, Risk
from app.store import MeetingStore


def _m(mid, *, actions=(), decisions=(), risks=()):
    return Meeting(id=mid, transcript="t", lines=[], num_speakers=0,
                   minutes=Minutes(summary="s"),
                   actions=list(actions), decisions=list(decisions), risks=list(risks))


def test_open_actions_filtered_by_owner_across_meetings():
    s = MeetingStore(":memory:")
    s.save(_m("m1", actions=[
        Action(id="a1", text="x", owner="PERSON:x", status="open"),
        Action(id="a2", text="y", owner="PERSON:y", status="open"),
        Action(id="a3", text="z", owner="PERSON:x", status="done"),
    ]))
    s.save(_m("m2", actions=[Action(id="a4", text="w", owner="PERSON:x", status="open")]))

    open_x = s.open_actions(owner="PERSON:x")
    assert {a["id"] for a in open_x} == {"a1", "a4"}   # across meetings, only open, only owner x


def test_all_open_actions_when_no_owner_filter():
    s = MeetingStore(":memory:")
    s.save(_m("m1", actions=[
        Action(id="a1", text="x", owner="PERSON:x", status="open"),
        Action(id="a2", text="y", owner="PERSON:y", status="done"),
    ]))
    assert {a["id"] for a in s.open_actions()} == {"a1"}


def test_decision_lineage_follows_supersedes_chain():
    s = MeetingStore(":memory:")
    s.save(_m("m1", decisions=[
        Decision(id="d_old", text="the v2 API"),
        Decision(id="d_new", text="revise to v3", supersedes="d_old"),
        Decision(id="d_newest", text="final v3 w/ adapter", supersedes="d_new"),
    ]))
    chain = [d["id"] for d in s.decision_lineage("d_newest")]
    assert chain == ["d_newest", "d_new", "d_old"]   # newest → what it replaced → ...


def test_resaving_a_meeting_replaces_its_registry_rows():
    s = MeetingStore(":memory:")
    s.save(_m("m1", actions=[Action(id="a1", text="x", status="open"),
                             Action(id="a2", text="y", status="open")]))
    # re-save the SAME meeting id with fewer actions → registry reflects the new state
    s.save(_m("m1", actions=[Action(id="a1", text="x", status="open")]))
    assert {a["id"] for a in s.open_actions()} == {"a1"}


def test_risks_registry_lists_across_meetings():
    s = MeetingStore(":memory:")
    s.save(_m("m1", risks=[Risk(id="r1", text="data-loss risk", severity="high")]))
    s.save(_m("m2", risks=[Risk(id="r2", text="budget overrun", severity="medium")]))
    assert {r["id"] for r in s.all_risks()} == {"r1", "r2"}


# --- the /actions registry endpoint (conftest `client`: stub mode + :memory: db) ---

def test_actions_endpoint_lists_open_actions(client):
    client.app.state.store.save(_m("m1", actions=[
        Action(id="a1", text="x", owner="Maria", status="open"),
        Action(id="a2", text="y", status="done"),
    ]))
    assert [a["id"] for a in client.get("/actions").json()] == ["a1"]   # only open


def test_decisions_endpoint_lists_all_decisions_optionally_by_owner(client):
    client.app.state.store.save(_m("m1", decisions=[
        Decision(id="d1", text="proceed", owner="Maria", status="decided"),
        Decision(id="d2", text="defer", status="deferred"),
    ]))
    assert {d["id"] for d in client.get("/decisions").json()} == {"d1", "d2"}
    assert [d["id"] for d in client.get("/decisions", params={"owner": "Maria"}).json()] == ["d1"]


def test_risks_endpoint_lists_all_risks(client):
    client.app.state.store.save(_m("m1", risks=[
        Risk(id="r1", text="data-loss risk", severity="high"),
        Risk(id="r2", text="budget overrun", severity="medium"),
    ]))
    assert {r["id"] for r in client.get("/risks").json()} == {"r1", "r2"}


def test_decision_lineage_endpoint_returns_supersession_chain(client):
    client.app.state.store.save(_m("m1", decisions=[
        Decision(id="d_old", text="the v2 API"),
        Decision(id="d_new", text="revise to v3", supersedes="d_old"),
    ]))
    chain = [d["id"] for d in client.get("/decisions/d_new/lineage").json()]
    assert chain == ["d_new", "d_old"]
