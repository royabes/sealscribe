"""Opt-in live WhisperX transcription test.

Skipped unless SPEECH_WHISPERX_MODEL points to a local CTranslate2 model (and
whisperx is installed). Run with:

    SPEECH_WHISPERX_MODEL=./models/whisper-large-v3-ct2 \
      pytest tests/test_transcription_whisperx_live.py
"""

import io
import os
import struct
import wave

import pytest

from app import services
from app.config import Settings

MODEL = os.environ.get("SPEECH_WHISPERX_MODEL")

pytestmark = pytest.mark.skipif(not MODEL, reason="SPEECH_WHISPERX_MODEL not set")


def _silent_wav(seconds: int = 1, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<" + "h" * (rate * seconds), *([0] * rate * seconds)))
    return buf.getvalue()


async def test_live_whisperx_transcription():
    pytest.importorskip("whisperx")
    opt = {"name": "whisperx-live", "backend": "whisperx", "model_id": MODEL}
    settings = Settings(dev_stub_mode=False, require_auth=False)

    res = await services.transcribe(_silent_wav(), opt, "en", settings)

    assert res["stub"] is False
    assert "text" in res and isinstance(res["text"], str)
    assert "segments" in res
