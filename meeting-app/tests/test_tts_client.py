"""PlatformClient.tts — proxy to the platform's Kokoro /v1/audio/speech, returning WAV
bytes. Used by the consultant's optional voice. httpx is mocked."""

import httpx
import pytest

from app import platform_client
from app.config import Settings
from app.platform_client import PlatformClient, PlatformError


def test_tts_posts_to_speech_endpoint(monkeypatch):
    captured = {}

    def fake_post(url, **kw):
        captured["url"] = url
        captured["json"] = kw.get("json")
        captured["headers"] = kw.get("headers")
        return httpx.Response(200, content=b"RIFFWAVE", request=httpx.Request("POST", url))

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    s = Settings(dev_stub_mode=False, platform_base_url="http://platform.test",
                 platform_api_key="pk", tts_voice="af_heart")
    audio = PlatformClient(s).tts("decision needs an owner")

    assert audio == b"RIFFWAVE"
    assert captured["url"] == "http://platform.test/v1/audio/speech"
    assert captured["json"]["input"] == "decision needs an owner"
    assert captured["json"]["voice"] == "af_heart"
    assert captured["headers"]["Authorization"] == "Bearer pk"


def test_tts_raises_platform_error_on_failure(monkeypatch):
    def fake_post(url, **kw):
        return httpx.Response(503, text="down", request=httpx.Request("POST", url))

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    s = Settings(dev_stub_mode=False, platform_base_url="http://platform.test")
    with pytest.raises(PlatformError):
        PlatformClient(s).tts("hello")
