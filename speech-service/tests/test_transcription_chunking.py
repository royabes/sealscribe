"""Unit tests for long-audio chunking in the vLLM transcription client.

vLLM's /v1/audio/transcriptions rejects audio over a hard ~25 MB file-size cap
(~13.6 min of 16 kHz mono), returning 400. Real meetings run far longer, so the
gateway splits over-limit PCM WAV into time windows, transcribes each, and merges
the segments back with their time offsets. large-v3's real-time factor on the GPU
is ~0.05, so the windows are transcribed concurrently and stay well under any
request timeout. httpx is mocked — no GPU/network needed.
"""

import io
import wave

import httpx
import pytest

from app import services
from app.config import Settings


def _make_wav(seconds: float, rate: int = 16000) -> bytes:
    """A valid PCM mono WAV of `seconds` of silence at `rate` Hz, 16-bit."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _real_settings(**over):
    base = dict(dev_stub_mode=False, require_auth=False, vllm_endpoint="http://localhost:8000")
    base.update(over)
    return Settings(**base)


_OPT = {"name": "whisper-large-v3", "backend": "vllm", "model_id": "openai/whisper-large-v3"}


def test_split_wav_windows_offsets_and_validity():
    """A 30s WAV split at 10s → 3 windows at offsets 0/10/20, each a valid WAV,
    preserving the total frame count."""
    audio = _make_wav(30)
    windows = services._split_wav_windows(audio, window_s=10.0)

    assert [round(off, 3) for off, _ in windows] == [0.0, 10.0, 20.0]
    total = 0
    for _, wav_bytes in windows:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1
            total += w.getnframes()
    assert total == 30 * 16000  # no samples lost across the split


def test_split_wav_windows_returns_none_for_non_wav():
    """Non-WAV bytes aren't splittable → None, so the caller falls back to one shot."""
    assert services._split_wav_windows(b"not a wav at all", window_s=10.0) is None


async def test_large_audio_is_chunked_and_segments_merged(monkeypatch):
    """Audio over the chunk threshold is split, each window transcribed, and the
    segments merged with their window time offsets (so timestamps stay global)."""
    calls = []

    async def fake_post(url, **kwargs):
        calls.append(kwargs["files"]["file"][1])
        # Each window reports one 0–5s segment; after merge they must be offset.
        return httpx.Response(
            200,
            json={"text": "window text", "segments": [{"start": 0.0, "end": 5.0, "text": "seg"}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(services, "_post", fake_post)

    audio = _make_wav(30)  # ~960 KB > the 1 KB threshold below
    settings = _real_settings(transcription_chunk_bytes=1024, transcription_window_s=10.0)
    result = await services.transcribe(audio, dict(_OPT), None, settings)

    assert len(calls) == 3  # split into three 10s windows
    # Segment starts are offset to the global timeline, not all zero.
    assert [s["start"] for s in result["segments"]] == [0.0, 10.0, 20.0]
    assert [s["end"] for s in result["segments"]] == [5.0, 15.0, 25.0]
    assert result["text"] == "window text window text window text"
    assert result["model"] == "whisper-large-v3"
    assert result["stub"] is False


async def test_small_audio_is_single_shot(monkeypatch):
    """Audio under the threshold is sent in a single request (no chunking overhead)."""
    calls = []

    async def fake_post(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, json={"text": "hi"}, request=httpx.Request("POST", url))

    monkeypatch.setattr(services, "_post", fake_post)

    result = await services.transcribe(_make_wav(2), dict(_OPT), None, _real_settings())
    assert len(calls) == 1
    assert result["text"] == "hi"


async def test_transient_window_failure_is_retried(monkeypatch):
    """A transient backend error on one window is retried, not fatal — so a single
    blip doesn't escalate into a whole-meeting re-transcription."""
    calls = {"n": 0}

    async def fake_post(url, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # first window call blips, then recovers
            raise httpx.TimeoutException("transient")
        return httpx.Response(
            200,
            json={"text": "w", "segments": [{"start": 0.0, "end": 5.0, "text": "s"}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(services, "_post", fake_post)

    settings = _real_settings(
        transcription_chunk_bytes=1024,
        transcription_window_s=10.0,
        transcription_window_retry_backoff_s=0.0,
    )
    result = await services.transcribe(_make_wav(30), dict(_OPT), None, settings)

    assert len(result["segments"]) == 3  # all 3 windows present despite the blip
    assert calls["n"] == 4               # 3 windows + 1 retry


async def test_window_permanent_failure_raises_503_no_partial(monkeypatch):
    """If a window keeps failing, the whole request fails cleanly (503) — never a
    silently-truncated partial transcript."""

    async def fake_post(url, **kwargs):
        raise httpx.TimeoutException("backend down")

    monkeypatch.setattr(services, "_post", fake_post)

    settings = _real_settings(
        transcription_chunk_bytes=1024,
        transcription_window_s=10.0,
        transcription_window_retry_backoff_s=0.0,
    )
    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(_make_wav(30), dict(_OPT), None, settings)
    assert exc.value.status_code == 503


async def test_oversize_unsplittable_audio_gives_clear_message(monkeypatch):
    """A >cap non-WAV upload can't be chunked → single-shot → vLLM 400. The error
    should name the size/format constraint, not a generic 'backend unavailable'."""

    async def fake_post(url, **kwargs):
        return httpx.Response(
            400,
            json={"error": {"message": "Maximum file size exceeded (parameter=audio_filesize_mb)"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(services, "_post", fake_post)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(b"not-a-wav-blob", dict(_OPT), None, _real_settings())
    assert exc.value.status_code == 503
    detail = exc.value.detail.lower()
    assert "size" in detail or "wav" in detail
