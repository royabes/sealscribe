"""Opt-in live diarization test against real pyannote.

Skipped unless SPEECH_PYANNOTE_HF_TOKEN is set (and pyannote.audio is installed).
If the backend can't run, the gateway returns 503 and the test skips. Run with:

    SPEECH_PYANNOTE_HF_TOKEN=hf_xxx pytest tests/test_diarization_live.py
"""

import io
import os
import shutil
import struct
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
TOKEN = os.environ.get("SPEECH_PYANNOTE_HF_TOKEN")

pytestmark = pytest.mark.skipif(not TOKEN, reason="SPEECH_PYANNOTE_HF_TOKEN not set")


def _silent_wav(seconds: int = 2, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<" + "h" * (rate * seconds), *([0] * rate * seconds)))
    return buf.getvalue()


def test_live_diarization_returns_segments(tmp_path):
    pytest.importorskip("pyannote.audio")
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC, cfg)
    settings = Settings(
        dev_stub_mode=False,
        require_auth=False,
        pyannote_hf_token=TOKEN,
        models_config_path=str(cfg),
    )
    client = TestClient(create_app(settings))

    files = {"file": ("a.wav", _silent_wav(), "audio/wav")}
    r = client.post("/v1/diarize", files=files, data={"num_speakers": "1"})
    if r.status_code == 503:
        pytest.skip(f"diarization backend unavailable: {r.json()}")

    assert r.status_code == 200
    body = r.json()
    assert "segments" in body and body["stub"] is False
