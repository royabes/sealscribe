"""Advisor — the PRIVATE individual coach (a second persona, shown only to the user).
Reuses the same fail-closed redact→LLM→restore sandwich as the Facilitator. Two surfaces:
advise() (private coaching on the live window) and rewrite() (the phrase-rewriter)."""

import pytest

from app import consultant
from app.config import Settings


class FakeClient:
    def __init__(self, content="Could we revisit the firm vs estimate question?"):
        self.calls = []
        self._content = content

    def frontier_chat(self, system, user, *, redact=True, system_suffix_fn=None, opaque_tokens=False):
        self.calls.append({"system": system, "user": user, "redact": redact})
        return {"content": self._content, "missing_placeholders": [], "redaction": {"applied": True}, "stub": False}


def _s(**over):
    base = dict(dev_stub_mode=False, frontier_base_url="http://brain.test", frontier_model="g")
    base.update(over)
    return Settings(**base)


def test_advise_uses_the_private_advisor_persona():
    c = FakeClient()
    out = consultant.advise("we just agreed to the 2.4M spend without a firm quote", settings=_s(), client=c)
    assert out["persona"] == "advisor"
    assert "Advisor" in c.calls[0]["system"] and c.calls[0]["redact"] is True
    assert out["text"]


def test_advise_nudge_rides_inside_user_content_so_it_is_redacted():
    c = FakeClient()
    consultant.advise("transcript", nudge="how do I push back on Maria?", settings=_s(), client=c)
    assert "how do I push back on Maria?" in c.calls[0]["user"]


def test_advise_empty_window_raises():
    with pytest.raises(ValueError):
        consultant.advise("   ", settings=_s(), client=FakeClient())


def test_advise_stub_mode_no_brain_call():
    c = FakeClient()
    out = consultant.advise("anything", settings=_s(dev_stub_mode=True), client=c)
    assert out["stub"] is True and c.calls == []


def test_rewrite_redacts_then_returns_the_variant():
    c = FakeClient(content="Could we double-check whether that date still holds?")
    out = consultant.rewrite("Tell Maria the date is wrong", "question", settings=_s(), client=c)
    assert out["text"] == "Could we double-check whether that date still holds?"
    assert c.calls[0]["redact"] is True            # the typed line (with a name) is redacted in transit
    assert "question" in c.calls[0]["system"].lower() or "?" in c.calls[0]["system"]


def test_rewrite_empty_raises():
    with pytest.raises(ValueError):
        consultant.rewrite("  ", "soften", settings=_s(), client=FakeClient())


def test_rewrite_stub_mode():
    out = consultant.rewrite("a blunt line", "soften", settings=_s(dev_stub_mode=True), client=FakeClient())
    assert out["stub"] is True
