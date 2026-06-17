"""Recorded-meeting flow: transcription + diarization (+ merge) + summary.

Orchestrates the per-capability services into one "who said what + minutes" result.
Runs fully in stub mode (no GPU); the merge path is exercised by mocking a
timestamped transcript.
"""

from pathlib import Path

from app import services
from app.config import Settings
from app.registry import ModelRegistry

SRC_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.yaml"


def _registry():
    return ModelRegistry(str(SRC_CONFIG))


def _stub_settings():
    return Settings(dev_stub_mode=True, require_auth=False, models_config_path=str(SRC_CONFIG))


async def test_recorded_meeting_stub_flow():
    result = await services.process_recorded_meeting(b"RIFFwav", _registry(), _stub_settings())

    assert result["stub"] is True
    assert "stub transcription" in result["text"]
    assert result["num_speakers"] == 2
    # Stub STT now returns timestamps, so segments are merged "who said what".
    assert len(result["segments"]) == 2
    assert all(s["speaker"] and s["text"] for s in result["segments"])
    assert "minutes" in result["summary"]  # default style
    assert set(result["models"]) == {"transcription", "diarization", "summarization"}


async def test_recorded_meeting_merges_timestamped_transcript(monkeypatch):
    async def fake_transcribe(audio, opt, lang, settings):
        return {
            "text": "kumusta mabuti naman",
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "kumusta"},
                {"start": 3.0, "end": 4.5, "text": "mabuti naman"},
            ],
            "model": "whisper-large-v3",
            "stub": False,
        }

    async def fake_diarize(audio, opt, n, settings):
        return {
            "segments": [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.5, "text": None},
                {"speaker": "SPEAKER_01", "start": 2.5, "end": 5.0, "text": None},
            ],
            "num_speakers": 2,
            "model": "pyannote-community-1",
            "stub": False,
        }

    async def fake_summarize(text, style, opt, settings):
        return {"summary": "- decision", "model": "local-llm", "stub": False}

    monkeypatch.setattr(services, "transcribe", fake_transcribe)
    monkeypatch.setattr(services, "diarize", fake_diarize)
    monkeypatch.setattr(services, "summarize", fake_summarize)

    result = await services.process_recorded_meeting(
        b"x", _registry(), _stub_settings(), style="minutes"
    )

    # Transcript segments were merged with diarization → speaker-labeled "who said what".
    assert [s["speaker"] for s in result["segments"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert [s["text"] for s in result["segments"]] == ["kumusta", "mabuti naman"]
    assert result["stub"] is False
    assert result["summary"] == "- decision"


async def test_recorded_meeting_fills_nearest_speaker(monkeypatch):
    """The user-facing meeting flow uses fill_nearest=True: a transcript segment
    that overlaps no diarization turn still gets a speaker (the nearest), never None."""
    async def fake_transcribe(audio, opt, lang, settings):
        return {
            "text": "one two",
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "one"},
                {"start": 30.0, "end": 31.0, "text": "two"},  # overlaps no turn
            ],
            "model": "whisper-large-v3",
            "stub": False,
        }

    async def fake_diarize(audio, opt, n, settings):
        return {
            "segments": [{"speaker": "SPEAKER_00", "start": 0.0, "end": 3.0, "text": None}],
            "num_speakers": 1,
            "model": "pyannote-3.1",
            "stub": False,
        }

    async def fake_summarize(text, style, opt, settings):
        return {"summary": "- ok", "model": "local-llm", "stub": False}

    monkeypatch.setattr(services, "transcribe", fake_transcribe)
    monkeypatch.setattr(services, "diarize", fake_diarize)
    monkeypatch.setattr(services, "summarize", fake_summarize)

    result = await services.process_recorded_meeting(b"x", _registry(), _stub_settings())
    # The far-away "two" segment is attributed to the only (nearest) speaker, not None.
    assert [s["speaker"] for s in result["segments"]] == ["SPEAKER_00", "SPEAKER_00"]


def test_diarize_endpoint_passes_speaker_bounds(client, monkeypatch):
    """/v1/diarize forwards optional min_speakers/max_speakers bounds to the service."""
    captured = {}

    async def fake_diarize(audio, opt, num_speakers, settings, min_speakers=None, max_speakers=None):
        captured.update(num=num_speakers, mn=min_speakers, mx=max_speakers)
        return {"segments": [], "num_speakers": 0, "model": opt["name"], "stub": True}

    monkeypatch.setattr(services, "diarize", fake_diarize)
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/v1/diarize", files=files, data={"min_speakers": "2", "max_speakers": "5"})
    assert r.status_code == 200
    assert captured == {"num": None, "mn": 2, "mx": 5}


def test_diarize_endpoint_rejects_inverted_bounds(client):
    """min_speakers > max_speakers is a client error (422), not a backend 503."""
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/v1/diarize", files=files, data={"min_speakers": "5", "max_speakers": "2"})
    assert r.status_code == 422


def test_diarize_endpoint_rejects_nonpositive_speakers(client):
    """Speaker counts must be >= 1 (FastAPI ge=1) → 422, not a backend call."""
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/v1/diarize", files=files, data={"num_speakers": "0"})
    assert r.status_code == 422


def test_meetings_endpoint_stub(client):
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/v1/meetings", files=files, data={"style": "minutes", "num_speakers": "2"})
    assert r.status_code == 200
    body = r.json()
    assert body["stub"] is True
    assert "text" in body and "segments" in body and "summary" in body
    assert body["num_speakers"] == 2
