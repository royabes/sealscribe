"""POST /ai/consult — the AI consultant endpoint (M1). Opt-in; stub-friendly; and
fail-closed: a down redactor yields 502 with ZERO outbound frontier calls."""

import httpx
from fastapi.testclient import TestClient

from app import platform_client
from app.config import Settings
from app.main import create_app


def _client(**over):
    base = dict(dev_stub_mode=True, consult_enabled=True)
    base.update(over)
    return TestClient(create_app(Settings(**base)))


def test_config_reports_enabled_flag():
    assert _client(consult_enabled=True).get("/ai/consult/config").json()["enabled"] is True
    assert _client(consult_enabled=False).get("/ai/consult/config").json()["enabled"] is False


def test_config_reports_team_roster():
    # the specialized consultant teams (engineering/budget/security/schedule) are advertised so the UI
    # can show the roster; the inert 'consultant' default is not listed as a specialist team.
    teams = _client(consult_enabled=True).get("/ai/consult/config").json().get("teams")
    assert isinstance(teams, list)
    assert "consultant" not in teams


def test_consult_disabled_returns_404():
    assert _client(consult_enabled=False).post("/ai/consult", json={"text": "hi"}).status_code == 404


def test_consult_stub_returns_suggestion():
    r = _client().post("/ai/consult", json={"text": "We decided to ship the next milestone."})
    assert r.status_code == 200
    body = r.json()
    assert body["persona"] == "facilitator"
    assert body["stub"] is True
    assert body["text"]


def test_consult_empty_text_returns_422():
    assert _client().post("/ai/consult", json={"text": "   "}).status_code == 422


def test_advise_endpoint_returns_private_coaching(client=None):
    r = _client().post("/ai/advise", json={"text": "we agreed to the 2.4M spend with no firm quote"})
    assert r.status_code == 200
    b = r.json()
    assert b["persona"] == "advisor" and b["stub"] is True and b["text"]


def test_rewrite_endpoint_returns_a_variant():
    r = _client().post("/ai/rewrite", json={"text": "this date won't work", "mode": "soften"})
    assert r.status_code == 200 and r.json()["text"]


def test_advise_and_rewrite_404_when_disabled():
    assert _client(consult_enabled=False).post("/ai/advise", json={"text": "x"}).status_code == 404
    assert _client(consult_enabled=False).post("/ai/rewrite", json={"text": "x"}).status_code == 404


def _live_app(monkeypatch, fake_post):
    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    return _client(dev_stub_mode=False, consult_enabled=True, summarizer="frontier",
                   frontier_base_url="http://brain.test", frontier_model="g",
                   redact_base_url="http://gw.test", platform_base_url="http://platform.test",
                   redact_before_frontier=False, request_retries=0)


def test_consult_voice_off_makes_zero_speech_calls(monkeypatch):
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        if "/v1/chat/completions" in url:
            return httpx.Response(200, json={"choices": [{"message": {"content": "advice"}}]},
                                  request=httpx.Request("POST", url))
        return httpx.Response(200, content=b"WAV", request=httpx.Request("POST", url))

    r = _live_app(monkeypatch, fake_post).post("/ai/consult", json={"text": "decision made", "voice": False})
    assert r.status_code == 200
    assert r.json().get("audio_b64") is None
    assert not any("/v1/audio/speech" in u for u in calls)  # voice OFF = no TTS


def test_consult_voice_on_returns_audio(monkeypatch):
    def fake_post(url, **kw):
        if "/v1/chat/completions" in url:
            return httpx.Response(200, json={"choices": [{"message": {"content": "advice"}}]},
                                  request=httpx.Request("POST", url))
        if "/v1/audio/speech" in url:
            return httpx.Response(200, content=b"WAVDATA", request=httpx.Request("POST", url))
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    r = _live_app(monkeypatch, fake_post).post("/ai/consult", json={"text": "decision made", "voice": True})
    assert r.status_code == 200
    import base64
    assert base64.b64decode(r.json()["audio_b64"]) == b"WAVDATA"


def test_consult_fail_closed_when_redaction_down(monkeypatch):
    """Redactor 503 → consult 502 and the frontier brain is NEVER called."""
    calls = []

    def fake_post(url, **kw):
        calls.append(url)
        if "/v1/redact" in url:
            return httpx.Response(503, json={"error": {"message": "NER down"}},
                                  request=httpx.Request("POST", url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "LEAK"}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    app = _client(dev_stub_mode=False, consult_enabled=True, summarizer="frontier",
                  frontier_base_url="http://brain.test", frontier_model="g",
                  redact_base_url="http://gw.test", request_retries=0)
    r = app.post("/ai/consult", json={"text": "Si Maria, sensitive operational detail."})
    assert r.status_code == 502
    assert not any("/v1/chat/completions" in u for u in calls)
