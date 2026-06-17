"""Live integration test for real STT against a vLLM ASR server (SPEC AC-1 shape).

Opt-in: skipped unless SPEECH_VLLM_ENDPOINT is set AND the server is reachable, so
the default unit/CI run (no GPU) stays green. When a vLLM ASR server is up, run with:

    SPEECH_VLLM_ENDPOINT=http://localhost:8000 pytest tests/test_transcription_vllm_live.py

This proves the non-stub path end-to-end: gateway → vLLM → OpenAI-compatible transcript.
Real WER (AC-1's ≤15% target) is validated separately with a held-out
audio set; this test only asserts the contract shape against the live backend.
"""

import io
import os
import struct
import wave
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
ENDPOINT = os.environ.get("SPEECH_VLLM_ENDPOINT")


def _reachable(url: str) -> bool:
    """A vLLM server answers /health; any HTTP response means it's up."""
    try:
        httpx.get(f"{url.rstrip('/')}/health", timeout=httpx.Timeout(3.0, connect=2.0))
        return True
    except httpx.HTTPError:
        return False


# Short-circuits before any network call when the endpoint is unset (the common case).
pytestmark = pytest.mark.skipif(
    not ENDPOINT or not _reachable(ENDPOINT),
    reason="SPEECH_VLLM_ENDPOINT not set or vLLM ASR server not reachable",
)


def _silent_wav(seconds: int = 1, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<" + "h" * (rate * seconds), *([0] * rate * seconds)))
    return buf.getvalue()


def test_live_vllm_transcription_returns_openai_shape():
    settings = Settings(
        dev_stub_mode=False,
        require_auth=False,
        vllm_endpoint=ENDPOINT,
        models_config_path=str(SRC_CONFIG),
    )
    client = TestClient(create_app(settings))

    files = {"file": ("sample.wav", _silent_wav(), "audio/wav")}
    r = client.post(
        "/v1/audio/transcriptions", files=files, data={"model": "whisper-large-v3"}
    )

    assert r.status_code == 200, r.text
    body = r.json()
    assert "text" in body and isinstance(body["text"], str)
    assert body["stub"] is False
    assert body["model"] == "whisper-large-v3"
