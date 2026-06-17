"""Opt-in live TTS test against a real engine (e.g. Orpheus via vLLM).

Skipped unless SPEECH_TTS_ENDPOINT is set; if set but the backend is unreachable
the gateway returns 503 and the test skips. Run with:

    SPEECH_TTS_ENDPOINT=http://<host>:8003 pytest tests/test_tts_live.py
"""

import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
ENDPOINT = os.environ.get("SPEECH_TTS_ENDPOINT")

pytestmark = pytest.mark.skipif(not ENDPOINT, reason="SPEECH_TTS_ENDPOINT not set")


def test_live_tts_returns_real_audio(tmp_path):
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC, cfg)
    settings = Settings(
        dev_stub_mode=False,
        require_auth=False,
        tts_endpoint=ENDPOINT,
        models_config_path=str(cfg),
    )
    client = TestClient(create_app(settings))

    r = client.post(
        "/v1/audio/speech",
        json={"input": "Magandang umaga", "model": "orpheus", "voice": "tara"},
    )
    if r.status_code == 503:
        pytest.skip(f"TTS backend not reachable: {r.json()}")

    assert r.status_code == 200
    assert r.headers["x-speech-stub"] == "false"
    assert len(r.content) > 0
