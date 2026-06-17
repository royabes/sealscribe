"""M1.3 — platform error mapping + retry/timeout policy.

Real-mode transport must: retry transient failures (connection/timeout/network
and 5xx) up to `request_retries` times, never retry 4xx (a permanent client
error), and surface any final failure as PlatformError — which the API maps to
HTTP 502 (honest failure; never a fabricated transcript).
"""

import httpx
import pytest
from fastapi.testclient import TestClient

from app import platform_client
from app.config import Settings
from app.main import create_app
from app.platform_client import PlatformClient, PlatformError

OK_TRANSCRIPTION = {"text": "ok", "segments": [], "stub": False}


def _resp(status: int, payload: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "http://platform.test/x")
    return httpx.Response(status, json=payload if payload is not None else {}, request=req)


class _Sequencer:
    """Programmable fake for httpx.post: each call consumes the next behavior
    (an Exception to raise, or an httpx.Response to return); the last repeats."""

    def __init__(self, behaviors):
        self.behaviors = list(behaviors)
        self.calls = 0
        self.last_kwargs = None

    def __call__(self, url, **kwargs):
        self.last_kwargs = kwargs
        b = self.behaviors[min(self.calls, len(self.behaviors) - 1)]
        self.calls += 1
        if isinstance(b, Exception):
            raise b
        return b


def _settings(**over) -> Settings:
    base = dict(
        dev_stub_mode=False,
        platform_base_url="http://platform.test",
        request_retries=2,
        retry_backoff=0.0,  # no real sleeping in tests
    )
    base.update(over)
    return Settings(**base)


def _install(monkeypatch, seq):
    monkeypatch.setattr(platform_client.httpx, "post", seq)
    return seq


def test_5xx_is_retried_then_raises_platform_error(monkeypatch):
    seq = _install(monkeypatch, _Sequencer([_resp(503, {"detail": "backend down"})]))
    client = PlatformClient(_settings(request_retries=2))
    with pytest.raises(PlatformError):
        client.transcribe(b"AUDIO")
    assert seq.calls == 3  # initial + 2 retries


def test_transient_error_then_success(monkeypatch):
    seq = _install(
        monkeypatch,
        _Sequencer([httpx.ConnectError("refused"), httpx.ConnectError("refused"), _resp(200, OK_TRANSCRIPTION)]),
    )
    client = PlatformClient(_settings(request_retries=2))
    out = client.transcribe(b"AUDIO")
    assert out["text"] == "ok"
    assert seq.calls == 3


def test_4xx_is_not_retried(monkeypatch):
    seq = _install(monkeypatch, _Sequencer([_resp(400, {"detail": "empty audio file"})]))
    client = PlatformClient(_settings(request_retries=3))
    with pytest.raises(PlatformError):
        client.transcribe(b"AUDIO")
    assert seq.calls == 1  # permanent client error — no retry


def test_timeout_is_retried(monkeypatch):
    seq = _install(
        monkeypatch,
        _Sequencer([httpx.ReadTimeout("slow"), _resp(200, OK_TRANSCRIPTION)]),
    )
    client = PlatformClient(_settings(request_retries=2))
    assert client.transcribe(b"AUDIO")["text"] == "ok"
    assert seq.calls == 2


def test_request_uses_configured_timeout(monkeypatch):
    seq = _install(monkeypatch, _Sequencer([_resp(200, OK_TRANSCRIPTION)]))
    client = PlatformClient(_settings(request_timeout=4.5))
    client.transcribe(b"AUDIO")
    assert seq.last_kwargs["timeout"] == 4.5


def test_json_endpoint_retries_too(monkeypatch):
    """The JSON transport (summarize) shares the same retry policy."""
    seq = _install(
        monkeypatch,
        _Sequencer([_resp(502), _resp(200, {"summary": "done", "stub": False})]),
    )
    client = PlatformClient(_settings(request_retries=2))
    assert client.summarize("text")["summary"] == "done"
    assert seq.calls == 2


def test_api_maps_platform_failure_to_502(monkeypatch):
    seq = _install(monkeypatch, _Sequencer([httpx.ConnectError("refused")]))
    settings = _settings(request_retries=1)
    app_client = TestClient(create_app(settings), raise_server_exceptions=False)

    r = app_client.post(
        "/meetings",
        files={"file": ("a.wav", b"AUDIO", "audio/wav")},
        data={"title": "X"},
    )
    assert r.status_code == 502
    assert seq.calls == 2  # retried once, then mapped to 502 (not a 500)
