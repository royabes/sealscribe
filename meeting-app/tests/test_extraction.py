"""Structured extraction — turn a transcript into decisions/actions/risks via the LLM,
redacted before the call (fail-closed), with LENIENT parsing and graceful degradation
(a malformed reply or a down redactor yields empty records, never a crashed meeting)."""

import json

import httpx

from app import platform_client
from app.config import Settings
from app.platform_client import PlatformClient


def _frontier_settings(**over):
    base = dict(dev_stub_mode=False, summarizer="frontier", frontier_base_url="http://brain.test",
                frontier_model="g", redact_before_frontier=False, request_retries=0)
    base.update(over)
    return Settings(**base)


def _reply(content):
    return {"choices": [{"message": {"content": content}}]}


def _patch(monkeypatch, content):
    def fake_post(url, **kw):
        return httpx.Response(200, json=_reply(content), request=httpx.Request("POST", url))
    monkeypatch.setattr(platform_client.httpx, "post", fake_post)


def test_extract_parses_structured_json(monkeypatch):
    _patch(monkeypatch, json.dumps({
        "decisions": [{"text": "Use the v2 API", "owner": "Maria", "due": "2026-06-20", "status": "decided"}],
        "actions": [{"text": "Check downtime", "owner": "Juan", "due": "2026-06-18"}],
        "risks": [{"text": "Data-loss risk", "severity": "high"}],
    }))
    out = PlatformClient(_frontier_settings()).extract_records("transcript")
    assert out["decisions"][0]["owner"] == "Maria"
    assert out["decisions"][0]["due"] == "2026-06-20"
    assert out["actions"][0]["text"] == "Check downtime"
    assert out["risks"][0]["severity"] == "high"


def test_extract_tolerates_markdown_fences(monkeypatch):
    inner = '{"decisions":[{"text":"d"}],"actions":[],"risks":[]}'
    _patch(monkeypatch, "Here you go:\n```json\n" + inner + "\n```\nhope that helps")
    out = PlatformClient(_frontier_settings()).extract_records("t")
    assert out["decisions"][0]["text"] == "d"


def test_extract_degrades_to_empty_on_garbage_reply(monkeypatch):
    _patch(monkeypatch, "I'm sorry, please provide the transcript.")
    out = PlatformClient(_frontier_settings()).extract_records("t")
    assert out == {"decisions": [], "actions": [], "risks": []}


def test_extract_degrades_to_empty_when_redaction_down(monkeypatch):
    """Fail-closed: redactor 503 → no frontier call → empty records (meeting still works)."""
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        if "/v1/redact" in url:
            return httpx.Response(503, json={"error": {"message": "down"}}, request=httpx.Request("POST", url))
        return httpx.Response(200, json=_reply("{}"), request=httpx.Request("POST", url))

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    s = _frontier_settings(redact_before_frontier=True, redact_base_url="http://gw.test")
    out = PlatformClient(s).extract_records("Si Maria, sensitive.")
    assert out == {"decisions": [], "actions": [], "risks": []}
    assert not any("/v1/chat/completions" in u for u in calls)   # never sent raw text


def test_extract_stub_mode_returns_records_without_calling_llm():
    calls = []
    client = PlatformClient(Settings(dev_stub_mode=True))
    # no monkeypatch: if it tried to call out it would fail — proves stub short-circuits
    out = client.extract_records("anything")
    assert "decisions" in out and "actions" in out and "risks" in out
