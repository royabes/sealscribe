"""Opt-in frontier-summarizer tier — meeting-app calls an external LLM directly
for premium minutes, never through the local platform (SPEC §8 item 3)."""

import httpx

from app import platform_client
from app.config import Settings
from app.platform_client import PlatformClient


def _resp(status, payload):
    return httpx.Response(status, json=payload, request=httpx.Request("POST", "http://x"))


def test_summarize_frontier_routes_to_external_chat(monkeypatch):
    captured = {}

    def fake_post(url, **kw):
        captured["url"] = url
        captured["json"] = kw.get("json")
        captured["headers"] = kw.get("headers")
        return _resp(200, {"choices": [{"message": {"content": "- ship M2 Friday"}}]})

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)

    s = Settings(
        dev_stub_mode=False,
        summarizer="frontier",
        frontier_base_url="https://frontier.test",
        frontier_api_key="fk",
        frontier_model="claude-x",
        redact_before_frontier=False,  # isolate frontier routing (redaction tested separately)
    )
    out = PlatformClient(s).summarize("the meeting transcript", "minutes")

    assert out["summary"] == "- ship M2 Friday"
    assert out["stub"] is False
    assert captured["url"] == "https://frontier.test/v1/chat/completions"  # external, not the platform
    assert captured["json"]["model"] == "claude-x"
    assert "the meeting transcript" in str(captured["json"]["messages"])
    assert captured["headers"]["Authorization"] == "Bearer fk"


def test_summarize_platform_mode_unchanged(monkeypatch):
    captured = {}

    def fake_post(url, **kw):
        captured["url"] = url
        return _resp(200, {"summary": "local minutes", "stub": False})

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    out = PlatformClient(Settings(dev_stub_mode=False, platform_base_url="http://platform.test")).summarize("t", "minutes")

    assert out["summary"] == "local minutes"
    assert captured["url"] == "http://platform.test/v1/summarize"  # default stays local


def test_frontier_selected_without_url_raises():
    import pytest

    from app.platform_client import PlatformError

    s = Settings(dev_stub_mode=False, summarizer="frontier")  # no base_url
    with pytest.raises(PlatformError):
        PlatformClient(s).summarize("t", "minutes")
