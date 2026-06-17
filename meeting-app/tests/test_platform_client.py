"""Contract tests: real-mode PlatformClient ↔ speech-service.

Verifies (M1.1) that the client's real-mode requests and its parsing of the
platform's responses match speech-service's actual routes. No live server: the
canonical payloads below mirror speech-service `app/schemas.py`
(TranscriptionResponse / DiarizationResponse / SummarizeResponse) so this test
fails the day either side drifts. The live round-trip is covered separately by
the integration test (M1.2).
"""

import httpx
import pytest

from app import platform_client
from app.config import Settings
from app.pipeline import process_recorded_meeting
from app.platform_client import PlatformClient

# --- canonical speech-service response shapes (mirror its app/schemas.py) ---

TRANSCRIPTION = {
    "text": "Hello team. Let's start.",
    "model": "whisperx-base",
    "language": "en",
    "segments": [
        {"start": 0.0, "end": 2.5, "text": "Hello team."},
        {"start": 2.5, "end": 5.0, "text": "Let's start."},
    ],
    "stub": False,
}

DIARIZATION = {
    "segments": [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.5, "text": None},
        {"speaker": "SPEAKER_01", "start": 2.5, "end": 5.0, "text": None},
    ],
    "num_speakers": 2,
    "model": "pyannote-3.1",
    "stub": False,
}

SUMMARY_MINUTES = {"summary": "Team kicked off the standup.", "model": "qwen", "stub": False}
SUMMARY_ACTIONS = {
    "summary": "- Alice: prep the agenda\n- Bob: book the room",
    "model": "qwen",
    "stub": False,
}


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=None)

    def json(self):
        return self._payload


def _real_settings(**over) -> Settings:
    base = dict(
        dev_stub_mode=False,
        platform_base_url="http://platform.test",
        platform_api_key="sekret",
    )
    base.update(over)
    return Settings(**base)


@pytest.fixture
def recorder(monkeypatch):
    """Record outgoing platform requests and reply with canonical payloads.

    Dispatches by URL path; summarize is further keyed on the request's `style`
    so the two summarize calls (minutes/actions) get distinct replies.
    """
    calls = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, **kwargs})
        if url.endswith("/v1/audio/transcriptions"):
            return _FakeResponse(TRANSCRIPTION)
        if url.endswith("/v1/diarize"):
            return _FakeResponse(DIARIZATION)
        if url.endswith("/v1/summarize"):
            style = (kwargs.get("json") or {}).get("style")
            return _FakeResponse(SUMMARY_ACTIONS if style == "actions" else SUMMARY_MINUTES)
        if url.endswith("/v1/redact"):
            # No-op redactor (the canonical transcript has no PII): echo text + empty map.
            text = (kwargs.get("json") or {}).get("text", "")
            return _FakeResponse({"redacted_text": text, "mapping_id": None, "entities": [],
                                  "entity_count": 0, "stub": False, "mapping": {}})
        raise AssertionError(f"unexpected platform URL: {url}")

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    return calls


def test_transcribe_request_shape_and_parsing(recorder):
    client = PlatformClient(_real_settings())
    out = client.transcribe(b"AUDIO", model="whisperx-base", language="en")

    call = recorder[-1]
    assert call["url"] == "http://platform.test/v1/audio/transcriptions"
    assert "file" in call["files"]
    assert call["data"] == {"model": "whisperx-base", "language": "en"}
    assert call["headers"]["Authorization"] == "Bearer sekret"

    # Parsed shape is what merge/pipeline consume: text + {start,end,text} segments.
    assert out["text"] == TRANSCRIPTION["text"]
    assert out["segments"][0] == {"start": 0.0, "end": 2.5, "text": "Hello team."}
    assert out["stub"] is False


def test_transcribe_omits_optional_form_fields(recorder):
    """The pipeline calls transcribe(audio) with no model/language — those Form
    fields must be omitted (not sent as None), matching speech-service defaults."""
    client = PlatformClient(_real_settings())
    client.transcribe(b"AUDIO")
    assert recorder[-1]["data"] == {}


def test_diarize_request_shape_and_parsing(recorder):
    client = PlatformClient(_real_settings())
    out = client.diarize(b"AUDIO", num_speakers=2)

    call = recorder[-1]
    assert call["url"] == "http://platform.test/v1/diarize"
    assert "file" in call["files"]
    # num_speakers is form-encoded as a string; speech-service coerces it to int.
    assert call["data"] == {"num_speakers": "2"}

    assert out["num_speakers"] == 2
    seg = out["segments"][0]
    assert {"speaker", "start", "end"} <= seg.keys()
    assert seg["speaker"] == "SPEAKER_00"


def test_summarize_request_shape_and_parsing(recorder):
    client = PlatformClient(_real_settings())
    out = client.summarize("a transcript", style="minutes")

    call = recorder[-1]
    assert call["url"] == "http://platform.test/v1/summarize"
    assert call["json"] == {"text": "a transcript", "style": "minutes"}
    assert "files" not in call  # JSON body, not multipart

    assert out["summary"] == SUMMARY_MINUTES["summary"]


def test_no_auth_header_when_key_unset(recorder):
    client = PlatformClient(_real_settings(platform_api_key=None))
    client.transcribe(b"AUDIO")
    assert "Authorization" not in recorder[-1]["headers"]


def test_real_response_flows_through_pipeline(recorder):
    """End-to-end shape check: the platform's documented responses compose into a
    valid speaker-attributed Meeting with minutes — and nothing is flagged stub."""
    client = PlatformClient(_real_settings())
    meeting, _mapping = process_recorded_meeting(b"AUDIO", client, title="Standup", num_speakers=2)

    assert meeting.stub is False
    assert meeting.title == "Standup"
    assert meeting.transcript == TRANSCRIPTION["text"]   # no-op redact preserves it
    assert meeting.num_speakers == 2
    # Each line is speaker-attributed (from diarization) and timestamped.
    assert [line.speaker for line in meeting.lines] == ["SPEAKER_00", "SPEAKER_01"]
    assert all(line.end > line.start for line in meeting.lines)
    assert meeting.minutes.summary == SUMMARY_MINUTES["summary"]
    assert meeting.minutes.action_items == ["Alice: prep the agenda", "Bob: book the room"]

    # Real mode now redacts at ingest before summarizing (one /v1/redact pass).
    paths = [c["url"].rsplit("/", 1)[-1] for c in recorder]
    assert paths == ["transcriptions", "diarize", "redact", "summarize", "summarize"]
