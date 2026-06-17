"""Opt-in live integration test: meeting-app against a running speech-service.

Skipped unless MEETING_PLATFORM_BASE_URL is set AND its /healthz is reachable.
Exercises AC-4 (works against a live platform with only base_url + key) and AC-1
(POST /meetings returns speaker-attributed, timestamped lines). The probe audio
is a short silent WAV; the platform must return a transcript for it (always true
in the platform's stub mode — the default local config). Run with:

    MEETING_PLATFORM_BASE_URL=http://localhost:8080 pytest tests/test_integration_live.py
"""

import io
import os
import wave

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.platform_client import PlatformClient
from app.schemas import Meeting

BASE = os.environ.get("MEETING_PLATFORM_BASE_URL")
KEY = os.environ.get("MEETING_PLATFORM_API_KEY")


def _reachable(base: str) -> bool:
    try:
        r = httpx.get(f"{base.rstrip('/')}/healthz", timeout=2.0)
        return r.status_code < 500
    except (httpx.HTTPError, OSError):
        return False


# `not BASE` short-circuits so no network probe happens when the var is unset.
pytestmark = pytest.mark.skipif(
    not BASE or not _reachable(BASE),
    reason="set MEETING_PLATFORM_BASE_URL to a reachable speech-service to run live integration",
)


def _silent_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _live_settings() -> Settings:
    return Settings(dev_stub_mode=False, platform_base_url=BASE, platform_api_key=KEY)


def test_live_primitives_return_documented_shapes():
    """AC-4: the real-mode client reaches the live platform and each primitive
    returns its documented response shape."""
    client = PlatformClient(_live_settings())
    wav = _silent_wav()

    tr = client.transcribe(wav)
    assert isinstance(tr.get("text"), str)
    for seg in tr.get("segments") or []:
        assert {"start", "end", "text"} <= seg.keys()

    di = client.diarize(wav)
    assert isinstance(di.get("segments"), list)
    assert isinstance(di.get("num_speakers"), int)
    for seg in di["segments"]:
        assert {"speaker", "start", "end"} <= seg.keys()

    sm = client.summarize("Roy: let's ship M1. Bot: on it.", style="minutes")
    assert isinstance(sm.get("summary"), str)


def test_live_post_meeting_returns_meeting():
    """AC-1: POST /meetings against the live platform yields a structurally valid
    Meeting — speaker-attributed, timestamped lines plus minutes."""
    client = TestClient(create_app(_live_settings()))

    files = {"file": ("meeting.wav", _silent_wav(), "audio/wav")}
    r = client.post("/meetings", files=files, data={"title": "Live smoke", "num_speakers": "2"})
    assert r.status_code == 200, r.text

    body = r.json()
    Meeting(**body)  # full response-shape validation
    assert body["title"] == "Live smoke"
    assert isinstance(body["transcript"], str)
    assert isinstance(body["num_speakers"], int)
    for line in body["lines"]:
        assert {"speaker", "start", "end", "text"} <= line.keys()
        assert line["end"] >= line["start"]
    assert isinstance(body["minutes"]["summary"], str)
