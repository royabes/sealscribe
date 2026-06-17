"""TTS — /v1/audio/speech: flagged stub audio, real vLLM path, 503 fallbacks."""

import shutil
from pathlib import Path

import httpx
import pytest

from app import services
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient

SRC = Path(__file__).resolve().parents[1] / "config" / "models.yaml"


def _client(tmp_path, **over):
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC, cfg)
    base = dict(dev_stub_mode=True, models_config_path=str(cfg))
    base.update(over)
    return TestClient(create_app(Settings(**base)))


ORPHEUS = {"name": "orpheus", "backend": "vllm", "model_id": "canopylabs/orpheus-3b-0.1-ft"}


# --- stub path (endpoint) -----------------------------------------------------

def test_speech_stub_returns_flagged_audio(client):
    r = client.post("/v1/audio/speech", json={"input": "hello"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/")
    assert r.headers["x-speech-stub"] == "true"
    assert len(r.content) > 44  # bigger than a bare WAV header


# --- real vLLM (Orpheus) path -------------------------------------------------

async def test_synthesize_vllm_success(monkeypatch):
    captured = {}

    async def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return httpx.Response(200, content=b"AUDIOBYTES", request=httpx.Request("POST", url))

    monkeypatch.setattr(services, "_post", fake_post)
    settings = Settings(dev_stub_mode=False, require_auth=False, tts_endpoint="http://tts:8003")

    res = await services.synthesize(
        "hi there", dict(ORPHEUS), settings, voice="tara", expression="cheerful",
        reference_audio="Zm9v",
    )

    assert res["audio"] == b"AUDIOBYTES"
    assert res["stub"] is False
    assert captured["url"] == "http://tts:8003/v1/audio/speech"
    assert captured["json"]["input"] == "hi there"
    assert captured["json"]["voice"] == "tara"
    assert captured["json"]["expression"] == "cheerful"
    assert captured["json"]["reference_audio"] == "Zm9v"


async def test_synthesize_vllm_format_from_content_type(monkeypatch):
    """The returned format follows the backend's actual Content-Type, not the request."""

    async def fake_post(url, **kwargs):
        return httpx.Response(
            200,
            content=b"MP3BYTES",
            headers={"content-type": "audio/mpeg"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(services, "_post", fake_post)
    settings = Settings(dev_stub_mode=False, require_auth=False, tts_endpoint="http://tts:8003")

    res = await services.synthesize("hi", dict(ORPHEUS), settings, response_format="wav")
    assert res["format"] == "mp3"  # derived from Content-Type, not the requested "wav"


async def test_synthesize_vllm_unconfigured_503():
    settings = Settings(dev_stub_mode=False, require_auth=False, tts_endpoint=None)
    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.synthesize("hi", dict(ORPHEUS), settings)
    assert exc.value.status_code == 503


async def test_synthesize_vllm_error_503(monkeypatch):
    async def fake_post(url, **kwargs):
        raise httpx.TimeoutException("timed out")

    monkeypatch.setattr(services, "_post", fake_post)
    settings = Settings(dev_stub_mode=False, require_auth=False, tts_endpoint="http://tts:8003")
    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.synthesize("hi", dict(ORPHEUS), settings)
    assert exc.value.status_code == 503
    assert "unavailable" in exc.value.detail


def test_speech_real_backend_unconfigured_returns_503(tmp_path):
    client = _client(tmp_path, dev_stub_mode=False)  # no tts_endpoint
    r = client.post("/v1/audio/speech", json={"input": "hi", "model": "orpheus"})
    assert r.status_code == 503
    assert r.json()["error"]["type"] == "backend_unavailable"


# --- Kokoro (local) TTS path --------------------------------------------------

KOKORO = {"name": "kokoro", "backend": "kokoro", "model_id": "hexgrad/Kokoro-82M"}


async def test_synthesize_kokoro_success(monkeypatch):
    captured = {}

    def fake_loader(model_opt, settings):
        def _synth(text, voice):
            captured["text"] = text
            captured["voice"] = voice
            return b"KOKOROWAV"

        return _synth

    monkeypatch.setattr(services, "_load_kokoro_synth", fake_loader, raising=False)
    settings = Settings(dev_stub_mode=False, require_auth=False)

    res = await services.synthesize("kumusta", dict(KOKORO), settings, voice="af_heart")
    assert res["audio"] == b"KOKOROWAV"
    assert res["stub"] is False
    assert res["format"] == "wav"
    assert captured == {"text": "kumusta", "voice": "af_heart"}


async def test_synthesize_kokoro_error_returns_503(monkeypatch):
    def fake_loader(model_opt, settings):
        def _synth(text, voice):
            raise RuntimeError("kokoro decode failed")

        return _synth

    monkeypatch.setattr(services, "_load_kokoro_synth", fake_loader, raising=False)
    settings = Settings(dev_stub_mode=False, require_auth=False)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.synthesize("hi", dict(KOKORO), settings)
    assert exc.value.status_code == 503
    assert "unavailable" in exc.value.detail
