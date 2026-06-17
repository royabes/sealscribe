"""Redacted-at-rest — Increment 1, the encrypted per-meeting mapping primitive.

The per-meeting placeholder→value map is sealed (AES-256-GCM, AAD=meeting_id) inside the
save transaction. Fail-closed on wrong key / swapped row / missing row → {}, never a wrong
name. (Pipeline inversion — storing placeholders everywhere — builds on this next.)"""

import json
import os

import pytest

from app.pipeline import process_recorded_meeting
from app.platform_client import PlatformError
from app.schemas import Action, Meeting, Minutes, SpeakerLine
from app.store import MeetingStore

KEY = os.urandom(32)
_MAP = {"<PERSON_1>": "Maria Santos"}


def _redacted_meeting(mid="m1"):
    """A meeting as it is stored at rest — placeholders everywhere."""
    return Meeting(
        id=mid, title="<PERSON_1> sync", transcript="<PERSON_1> spoke about the migration",
        lines=[SpeakerLine(speaker="<PERSON_1>", start=0.0, end=1.0, text="<PERSON_1> spoke")],
        num_speakers=1,
        minutes=Minutes(summary="<PERSON_1> leads the program", action_items=["<PERSON_1>: do it"]),
        actions=[Action(id="a1", text="task for <PERSON_1>", owner="<PERSON_1>")],
    )


# ---- Increment 2: restore-on-read (rows stay redacted; restore at the read edge) ----

def test_get_restores_names_but_rows_stay_redacted():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_redacted_meeting(), mapping=_MAP)
    got = s.get("m1")
    assert "Maria Santos" in got.transcript
    assert got.lines[0].speaker == "Maria Santos" and "Maria Santos" in got.lines[0].text
    assert "Maria Santos" in got.minutes.summary and got.minutes.action_items == ["Maria Santos: do it"]
    assert got.actions[0].owner == "Maria Santos" and got.actions[0].text == "task for Maria Santos"
    assert got.title == "Maria Santos sync"
    # the DB row itself is STILL redacted
    raw = s._conn.execute("SELECT data FROM meetings WHERE id='m1'").fetchone()[0]
    assert "Maria" not in raw and "<PERSON_1>" in raw


def test_get_fails_closed_with_wrong_key(tmp_path):
    p = str(tmp_path / "m.db")
    MeetingStore(p, key=KEY).save(_redacted_meeting(), mapping=_MAP)
    got = MeetingStore(p, key=os.urandom(32)).get("m1")   # wrong key → cannot decrypt
    assert "Maria" not in got.transcript and "<PERSON_1>" in got.transcript   # placeholder, never a wrong name


def test_list_restores_names():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_redacted_meeting(), mapping=_MAP)
    assert "Maria Santos" in s.list()[0].transcript


def test_entity_owned_and_list_entities_restore_display():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_redacted_meeting(), mapping=_MAP)
    owned = s.entity_owned("PERSON:m1:<PERSON_1>")
    assert any("Maria Santos" in o["display"] for o in owned)
    ents = s.list_entities("PERSON")
    assert any(e["display"] == "Maria Santos" for e in ents)


def test_registry_queries_restore_owner_and_text():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_redacted_meeting(), mapping=_MAP)
    a = s.open_actions()[0]
    assert a["owner"] == "Maria Santos" and "Maria Santos" in a["text"]


# ---- Increment 3: post-redaction verifier (the NER-miss residual) ----

def test_residual_proper_noun_counter():
    from app.pipeline import _residual_proper_nouns
    assert _residual_proper_nouns("<PERSON_1> met Maria Santos at the office") >= 1   # name survived
    assert _residual_proper_nouns("<PERSON_1> spoke about the migration") == 0
    assert _residual_proper_nouns("Meeting Minutes and Key Decisions") == 0        # common headers, not names


def test_pipeline_flags_unverified_when_a_name_survives():
    # the fake redacts "Maria Santos"/"Juan dela Cruz" but NOT "Pedro Reyes" → it survives
    client = _FakeClient("Maria Santos and Pedro Reyes discussed the migration.")
    meeting, _ = process_recorded_meeting(b"a", client, title="t")
    assert meeting.redaction and meeting.redaction.get("unverified") is True
    assert meeting.redaction.get("residual_count", 0) >= 1


def test_pipeline_verified_when_all_names_redacted():
    client = _FakeClient("Maria Santos discussed the migration.")  # fully redacted by the fake
    meeting, _ = process_recorded_meeting(b"a", client, title="t")
    assert meeting.redaction and meeting.redaction.get("unverified") is False


# ---- Increment 4: search name-query lane (FTS holds placeholders; names via the map) ----

def test_search_by_real_name_via_decrypted_mapping():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_redacted_meeting("m1"), mapping=_MAP)   # transcript holds <PERSON_1>, not "Maria"
    res = s.search("Maria")                         # the name isn't in the FTS index at all
    hit = next((r for r in res if r["meeting_id"] == "m1"), None)
    assert hit is not None and "Maria Santos" in hit["snippet"]


def test_fts_search_snippets_are_restored():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_redacted_meeting("m1"), mapping=_MAP)
    hit = next(r for r in s.search("migration") if r["meeting_id"] == "m1")   # matches redacted text
    assert "<PERSON_1>" not in hit["snippet"]       # placeholders restored in the result


# ---- Increment 5: a redacted VIEW (restore=False) covers every field for the toggle/export ----

def test_get_restore_false_returns_stored_placeholders():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_redacted_meeting("m1"), mapping=_MAP)
    assert "Maria Santos" in s.get("m1").transcript                 # default: restored
    red = s.get("m1", restore=False)                                # the redacted view
    assert "<PERSON_1>" in red.transcript and "Maria" not in red.transcript
    assert red.actions[0].owner == "<PERSON_1>"                     # records/owners covered too


class _FakeClient:
    """Real-mode client whose gateway redacts the two known names to placeholders."""

    def __init__(self, transcript, speakers=None, fail_redact=False):
        self.s = type("S", (), {"dev_stub_mode": False, "summarizer": "platform"})()
        self._t = transcript
        self._spk = speakers or [{"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0}]
        self._fail = fail_redact

    def transcribe(self, audio):
        return {"text": self._t, "segments": [{"start": 0.0, "end": 2.0, "text": self._t}], "stub": False}

    def diarize(self, audio, num_speakers=None):
        return {"segments": self._spk, "num_speakers": len({s["speaker"] for s in self._spk}), "stub": False}

    def redact(self, text, reversible=True, return_mapping=False):
        if self._fail:
            raise PlatformError("gateway unavailable")
        red, m = text, {}
        for i, name in enumerate(["Maria Santos", "Juan dela Cruz"], 1):
            ph = f"<PERSON_{i}>"
            if name in red:
                red = red.replace(name, ph)
                m[ph] = name
        out = {"redacted_text": red, "mapping_id": None, "entities": [], "entity_count": len(m), "stub": False}
        if return_mapping:
            out["mapping"] = m
        return out

    def summarize(self, text, style="minutes", already_redacted=False):
        return {"summary": f"Minutes: {text}", "stub": False}   # echoes the (redacted) text

    def extract_records(self, text, already_redacted=False):
        owner = "<PERSON_1>" if "<PERSON_1>" in text else None
        return {"decisions": [{"text": text[:60], "owner": owner, "status": "decided"}], "actions": [], "risks": []}


def _all_at_rest_text(store, meeting) -> str:
    parts = [json.dumps(meeting.model_dump())]   # the object handed back to the API
    c = store._conn
    for tbl, cols in [("meetings", ["data", "title"]), ("meetings_fts", ["content", "title"]),
                      ("nodes", ["key", "display"]), ("edges", ["src", "dst"]),
                      ("decisions", ["text", "owner"]), ("actions", ["text", "owner"]),
                      ("risks", ["text", "owner"])]:
        for row in c.execute(f"SELECT {', '.join(cols)} FROM {tbl}").fetchall():
            parts += [str(v) for v in row if v]
    return " ".join(parts)


def test_db_leak_guard_no_real_name_on_any_surface():
    s = MeetingStore(":memory:", key=KEY)
    client = _FakeClient("Maria Santos will run the migration.",
                         speakers=[{"speaker": "Maria Santos", "start": 0.0, "end": 2.0}])
    meeting, mapping = process_recorded_meeting(b"a", client, title="1:1 with Maria Santos")
    s.save(meeting, mapping)

    blob = _all_at_rest_text(s, meeting)
    assert "Maria" not in blob and "Santos" not in blob   # NO real name at any at-rest surface
    assert "<PERSON_1>" in blob                            # placeholders are what's stored
    # transcript, title, speaker label, decision owner are all placeholders
    assert "<PERSON_1>" in meeting.transcript
    assert "Maria" not in (meeting.title or "")
    assert all("Maria" not in ln.speaker for ln in meeting.lines)
    assert meeting.decisions and "Maria" not in (meeting.decisions[0].owner or "")
    # the encrypted mapping still recovers the real name on-box
    assert s.get_mapping(meeting.id).get("<PERSON_1>") == "Maria Santos"


def test_save_fails_closed_when_redaction_unavailable():
    client = _FakeClient("Maria Santos spoke", fail_redact=True)
    with pytest.raises(PlatformError):
        process_recorded_meeting(b"a", client, title="t")   # never builds a meeting → nothing saved


def _m(mid):
    return Meeting(id=mid, transcript="<PERSON_1> spoke", lines=[], num_speakers=0,
                   minutes=Minutes(summary="s"))


def test_mapping_persisted_encrypted_and_roundtrips():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_m("m1"), mapping={"<PERSON_1>": "Maria Santos"})
    assert s.get_mapping("m1") == {"<PERSON_1>": "Maria Santos"}
    row = s._conn.execute("SELECT ciphertext FROM mappings WHERE meeting_id='m1'").fetchone()
    assert b"Maria" not in row[0] and b"Santos" not in row[0]   # ciphertext hides the name


def test_get_mapping_wrong_key_fails_closed(tmp_path):
    p = str(tmp_path / "m.db")
    MeetingStore(p, key=KEY).save(_m("m1"), mapping={"<PERSON_1>": "Maria"})
    assert MeetingStore(p, key=os.urandom(32)).get_mapping("m1") == {}   # wrong key → empty


def test_get_mapping_missing_returns_empty():
    assert MeetingStore(":memory:", key=KEY).get_mapping("nope") == {}


def test_save_without_mapping_is_fine():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_m("m1"))
    assert s.get_mapping("m1") == {}


def test_swapped_ciphertext_row_fails_closed():
    s = MeetingStore(":memory:", key=KEY)
    s.save(_m("m1"), mapping={"<PERSON_1>": "Maria"})
    s.save(_m("m2"), mapping={"<PERSON_1>": "Juan"})
    c2 = s._conn.execute("SELECT nonce, ciphertext FROM mappings WHERE meeting_id='m2'").fetchone()
    s._conn.execute("UPDATE mappings SET nonce=?, ciphertext=? WHERE meeting_id='m1'", c2)
    s._conn.commit()
    assert s.get_mapping("m1") == {}    # AAD mismatch → fails closed, never Juan's value
