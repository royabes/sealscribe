"""Redact-before-frontier policy: PII is stripped to on-prem placeholders BEFORE a
transcript leaves the box for the external frontier summarizer, and re-inserted on
return. Fail-closed: if the platform's redaction is unavailable, meeting-app refuses
to send the raw transcript to the frontier (degrade, never leak)."""

import httpx
import pytest

from app import platform_client
from app.config import Settings
from app.platform_client import PlatformClient, PlatformError


def _resp(status, payload):
    return httpx.Response(status, json=payload, request=httpx.Request("POST", "http://x"))


def _frontier_settings(**over):
    base = dict(
        dev_stub_mode=False,
        summarizer="frontier",
        platform_base_url="http://platform.test",
        platform_api_key="pk",
        frontier_base_url="https://frontier.test",
        frontier_model="claude-x",
        request_retries=0,
    )
    base.update(over)
    return Settings(**base)


def test_redacts_before_frontier_and_restores_locally(monkeypatch):
    calls = []

    def fake_post(url, **kw):
        calls.append((url, kw.get("json")))
        if "/v1/redact/restore" in url:
            return _resp(200, {"text": "Maria will follow up.", "restored": 1, "missing_placeholders": []})
        if "/v1/redact" in url:
            return _resp(200, {"redacted_text": "Si <PERSON_1> will follow up.",
                               "mapping_id": "rdx_1", "entities": [], "entity_count": 1, "stub": False})
        if "/v1/chat/completions" in url:
            return _resp(200, {"choices": [{"message": {"content": "<PERSON_1> will follow up."}}]})
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    out = PlatformClient(_frontier_settings()).summarize("Si Maria will follow up.", "minutes")

    # the external frontier received the REDACTED text — never the raw name
    frontier = [c for c in calls if "/v1/chat/completions" in c[0]][0]
    assert "Maria" not in str(frontier[1])
    assert "<PERSON_1>" in str(frontier[1])
    # the real name is re-inserted locally on the way back
    assert out["summary"] == "Maria will follow up."


def test_frontier_chat_routes_on_redacted_text_only(monkeypatch):
    """The team-routing suffix hook is invoked with the REDACTED window (never raw PII),
    and the chosen team's suffix reaches the LLM system prompt."""
    seen = {}

    def fake_post(url, **kw):
        if "/v1/redact/restore" in url:
            return _resp(200, {"text": "out", "restored": 0, "missing_placeholders": []})
        if "/v1/redact" in url:
            return _resp(200, {"redacted_text": "Si <PERSON_1> ran the migration",
                               "mapping_id": "m", "entities": [], "entity_count": 1, "stub": False})
        if "/v1/chat/completions" in url:
            seen["system"] = kw["json"]["messages"][0]["content"]
            return _resp(200, {"choices": [{"message": {"content": "ok"}}]})
        raise AssertionError(url)

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    got = {}

    def suffix_fn(redacted):
        got["text"] = redacted
        return "\n\nENGINEERING FOCUS"

    PlatformClient(_frontier_settings()).frontier_chat(
        "base", "Si Maria ran the migration", redact=True, system_suffix_fn=suffix_fn)

    assert "Maria" not in got["text"] and "<PERSON_1>" in got["text"]  # routed on redacted text
    assert "ENGINEERING FOCUS" in seen["system"]                       # team suffix reached the LLM


def test_fail_closed_when_gateway_in_stub_mode(monkeypatch):
    """A gateway in stub mode SKIPPED name NER (returns stub:true with only regex +
    dictionary redaction), so a conversational name can slip through. meeting-app
    must refuse to send to the frontier rather than leak it."""
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        if "/v1/redact" in url:
            # stub:true — NER skipped; the real name is still in the 'redacted' text
            return _resp(200, {"redacted_text": "Si Maria will follow up.",
                               "mapping_id": None, "entities": [], "entity_count": 0, "stub": True})
        return _resp(200, {"choices": [{"message": {"content": "LEAKED RAW SUMMARY"}}]})

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    with pytest.raises(PlatformError):
        PlatformClient(_frontier_settings()).summarize("Si Maria, sensitive PII.", "minutes")

    # stub redaction == NER did not run → the frontier was NEVER called
    assert not any("/v1/chat/completions" in u for u in calls)


def test_fail_closed_when_redaction_unavailable(monkeypatch):
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        if "/v1/redact" in url:
            return _resp(503, {"error": {"message": "redaction NER unavailable"}})
        return _resp(200, {"choices": [{"message": {"content": "LEAKED RAW SUMMARY"}}]})

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    with pytest.raises(PlatformError):
        PlatformClient(_frontier_settings()).summarize("Si Maria, sensitive PII.", "minutes")

    # the frontier was NEVER called — no raw transcript left the box
    assert not any("/v1/chat/completions" in u for u in calls)
