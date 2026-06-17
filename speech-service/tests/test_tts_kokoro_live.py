"""Opt-in live Kokoro TTS test.

Skipped unless SPEECH_KOKORO_LIVE is set (and the kokoro package is installed).
Kokoro is a lightweight local engine that can run on CPU. Run with:

    SPEECH_KOKORO_LIVE=1 pytest tests/test_tts_kokoro_live.py
"""

import os

import pytest

from app import services
from app.config import Settings

pytestmark = pytest.mark.skipif(
    not os.environ.get("SPEECH_KOKORO_LIVE"), reason="SPEECH_KOKORO_LIVE not set"
)


async def test_live_kokoro_tts_returns_audio():
    pytest.importorskip("kokoro")
    opt = {"name": "kokoro", "backend": "kokoro", "model_id": "hexgrad/Kokoro-82M"}
    settings = Settings(dev_stub_mode=False, require_auth=False)

    res = await services.synthesize("Magandang umaga", opt, settings, voice="af_heart")

    assert res["stub"] is False
    assert res["format"] == "wav"
    assert len(res["audio"]) > 44  # larger than a bare WAV header
