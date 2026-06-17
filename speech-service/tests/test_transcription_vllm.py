"""Unit tests for the real (non-stub) vLLM transcription client in app.services.

The client POSTs the audio to a vLLM server's OpenAI-compatible
`{VLLM_ENDPOINT}/v1/audio/transcriptions` endpoint. We mock httpx so no GPU /
network is needed; the live path is covered by a separate, opt-in integration test.
"""

import httpx
import pytest

from app import services
from app.config import Settings


def _real_settings(**over):
    """Settings with stub mode OFF and a vLLM endpoint configured."""
    base = dict(
        dev_stub_mode=False,
        require_auth=False,
        vllm_endpoint="http://localhost:8000",
    )
    base.update(over)
    return Settings(**base)


async def test_vllm_transcription_success(monkeypatch):
    captured = {}

    async def fake_post(url, **kwargs):
        captured["url"] = url
        captured["data"] = kwargs.get("data")
        captured["files"] = kwargs.get("files")
        return httpx.Response(
            200, json={"text": "kumusta ka na"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(services, "_post", fake_post)

    model_opt = {
        "name": "whisper-large-v3",
        "backend": "vllm",
        "model_id": "openai/whisper-large-v3",
    }
    result = await services.transcribe(b"RIFFfakewav", model_opt, "tl", _real_settings())

    # OpenAI-compatible shape: text from the backend, our friendly model name.
    assert result["text"] == "kumusta ka na"
    assert result["model"] == "whisper-large-v3"
    assert result["stub"] is False

    # Posted to the vLLM endpoint with the backend model_id and the audio bytes.
    assert captured["url"] == "http://localhost:8000/v1/audio/transcriptions"
    assert captured["data"]["model"] == "openai/whisper-large-v3"
    assert captured["files"]["file"][1] == b"RIFFfakewav"


async def test_vllm_option_endpoint_override(monkeypatch):
    """A transcription option may pin its own vLLM endpoint (e.g. qwen3-asr served
    on a separate vLLM process/port), overriding the shared SPEECH_VLLM_ENDPOINT."""
    captured = {}

    async def fake_post(url, **kwargs):
        captured["url"] = url
        captured["data"] = kwargs.get("data")
        return httpx.Response(
            200, json={"text": "salamat po"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(services, "_post", fake_post)

    model_opt = {
        "name": "qwen3-asr",
        "backend": "vllm",
        "model_id": "Qwen/Qwen3-ASR-1.7B",
        "endpoint": "http://qwen-box:8001",
    }
    result = await services.transcribe(
        b"x", model_opt, "fil", _real_settings(vllm_endpoint="http://localhost:8000")
    )

    assert result["text"] == "salamat po"
    assert result["model"] == "qwen3-asr"
    # Used the option's own endpoint, not the shared default, with its model_id.
    assert captured["url"] == "http://qwen-box:8001/v1/audio/transcriptions"
    assert captured["data"]["model"] == "Qwen/Qwen3-ASR-1.7B"


async def test_vllm_option_missing_model_id_raises_503():
    """A misconfigured vllm option (no model_id) fails clearly with a 503, not a 500."""
    model_opt = {"name": "broken", "backend": "vllm"}  # no model_id
    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(b"x", model_opt, None, _real_settings())
    assert exc.value.status_code == 503
    assert "model_id" in exc.value.detail


_VLLM_OPT = {
    "name": "whisper-large-v3",
    "backend": "vllm",
    "model_id": "openai/whisper-large-v3",
}


async def test_vllm_transcription_timeout_returns_503(monkeypatch):
    """A backend timeout surfaces as a 503, not an unhandled 500."""

    async def fake_post(url, **kwargs):
        raise httpx.TimeoutException("read timed out")

    monkeypatch.setattr(services, "_post", fake_post)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(b"x", dict(_VLLM_OPT), None, _real_settings())
    assert exc.value.status_code == 503
    assert "vllm" in exc.value.detail.lower()


async def test_vllm_transcription_upstream_error_returns_503(monkeypatch):
    """A non-2xx response from the vLLM server surfaces as a 503."""

    async def fake_post(url, **kwargs):
        return httpx.Response(500, text="boom", request=httpx.Request("POST", url))

    monkeypatch.setattr(services, "_post", fake_post)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(b"x", dict(_VLLM_OPT), None, _real_settings())
    assert exc.value.status_code == 503


async def test_vllm_transcription_parses_segments(monkeypatch):
    """Requests verbose_json and surfaces segment timestamps (for diarization merge)."""
    captured = {}

    async def fake_post(url, **kwargs):
        captured["data"] = kwargs.get("data")
        return httpx.Response(
            200,
            json={
                "text": "kumusta mabuti",
                "segments": [
                    {"start": 0.0, "end": 1.5, "text": "kumusta"},
                    {"start": 1.6, "end": 3.0, "text": "mabuti"},
                ],
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(services, "_post", fake_post)

    result = await services.transcribe(b"x", dict(_VLLM_OPT), None, _real_settings())

    assert captured["data"]["response_format"] == "verbose_json"
    assert [s["text"] for s in result["segments"]] == ["kumusta", "mabuti"]
    assert (result["segments"][0]["start"], result["segments"][0]["end"]) == (0.0, 1.5)
