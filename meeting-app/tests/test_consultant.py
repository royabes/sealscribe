"""Facilitator consultant brain (M1, on-demand text). Builds the persona prompt over a
transcript window and routes through the client's fail-closed frontier_chat sandwich.
The client is faked — no network."""

import pytest

from app import consultant
from app.config import Settings


class FakeClient:
    def __init__(self, content="- Decision X needs a named owner and a due date.", tts_fail=False):
        self.calls = []
        self.tts_calls = []
        self._content = content
        self._tts_fail = tts_fail

    def frontier_chat(self, system, user, *, redact=True, system_suffix_fn=None):
        # real frontier_chat calls the hook with REDACTED text; the fake passes `user`
        suffix = system_suffix_fn(user) if system_suffix_fn else ""
        self.calls.append({"system": system + suffix, "user": user, "redact": redact})
        return {"content": self._content, "missing_placeholders": [],
                "redaction": {"applied": True}, "stub": False}

    def tts(self, text):
        self.tts_calls.append(text)
        if self._tts_fail:
            raise RuntimeError("tts backend down")
        return b"WAVDATA"


def _s(**over):
    base = dict(dev_stub_mode=False, frontier_base_url="http://brain.test", frontier_model="gemma")
    base.update(over)
    return Settings(**base)


def test_consult_builds_persona_and_returns_text():
    c = FakeClient()
    out = consultant.consult("We will do the migration review.", settings=_s(), client=c)

    assert out["persona"] == "facilitator"
    assert out["text"]
    # the Facilitator persona is the system prompt; the window is the user content; redaction on
    assert "Facilitator" in c.calls[0]["system"]
    assert "migration review" in c.calls[0]["user"]
    assert c.calls[0]["redact"] is True


def test_consult_includes_nudge_in_user_content_so_it_is_redacted():
    c = FakeClient()
    consultant.consult("transcript here", nudge="focus on the budget for Maria", settings=_s(), client=c)
    # nudge rides INSIDE the user content → it goes through redaction with the window
    assert "focus on the budget for Maria" in c.calls[0]["user"]


def test_consult_empty_window_raises():
    with pytest.raises(ValueError):
        consultant.consult("   ", settings=_s(), client=FakeClient())


def test_consult_stub_mode_returns_flagged_stub_without_calling_brain():
    c = FakeClient()
    out = consultant.consult("anything", settings=_s(dev_stub_mode=True), client=c)
    assert out["stub"] is True
    assert c.calls == []  # no frontier call when meeting-app is itself stubbed


def test_consult_voice_off_makes_no_tts_call():
    c = FakeClient()
    out = consultant.consult("decision made", voice=False, settings=_s(), client=c)
    assert c.tts_calls == []          # voice OFF = zero TTS
    assert out.get("audio_b64") is None
    assert out["text"]                # text always present


def test_consult_voice_on_returns_audio():
    import base64
    c = FakeClient()
    out = consultant.consult("decision made", voice=True, settings=_s(), client=c)
    assert c.tts_calls == [out["text"]]            # the restored text is what's spoken
    assert base64.b64decode(out["audio_b64"]) == b"WAVDATA"


def test_consult_voice_failure_still_returns_text():
    c = FakeClient(tts_fail=True)
    out = consultant.consult("decision made", voice=True, settings=_s(), client=c)
    assert out["text"]                 # voice is additive — TTS failure never breaks the text
    assert out.get("audio_b64") is None


def test_consult_routes_to_team_and_applies_suffix():
    from app.agent_teams import Team, TeamRegistry
    reg = TeamRegistry(
        teams={"consultant": Team("consultant"),
               "engineering": Team("engineering", ("migration",), "ENGINEERING FOCUS")},
        default="consultant")
    c = FakeClient()
    out = consultant.consult("we ran the migration today", settings=_s(), client=c, teams=reg)
    assert out["team"] == "engineering"
    assert "ENGINEERING FOCUS" in c.calls[0]["system"]


def test_consult_without_teams_uses_base_persona():
    c = FakeClient()
    out = consultant.consult("anything", settings=_s(), client=c)
    assert out.get("team") in (None, "consultant")
