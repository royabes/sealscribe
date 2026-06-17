from app.config import Settings
from app.pipeline import process_recorded_meeting
from app.platform_client import PlatformClient, PlatformError


_STUB_S = type("S", (), {"dev_stub_mode": True})()   # skips the redact-at-ingest inversion


class _DiarizeDownClient:
    """Transcribe + summarize work; diarize fails (platform diarization unavailable)."""

    s = _STUB_S

    def transcribe(self, audio):
        return {
            "text": "hello world today",
            "segments": [{"start": 0.0, "end": 2.0, "text": "hello world today"}],
            "stub": False,
        }

    def diarize(self, audio, num_speakers=None):
        raise PlatformError("/v1/diarize failed: 503 backend_unavailable")

    def summarize(self, text, style="minutes", already_redacted=False):
        return {"summary": ("- ship it" if style != "actions" else "- do the thing"), "stub": False}

    def extract_records(self, text, already_redacted=False):
        return {"decisions": [], "actions": [], "risks": []}


def test_pipeline_degrades_when_diarization_unavailable():
    """When the platform's diarization is down, still return the real transcript +
    minutes (flagged, no speaker attribution) instead of failing the whole meeting."""
    m, _ = process_recorded_meeting(b"audio", _DiarizeDownClient(), title="T")

    assert m.transcript == "hello world today"        # real transcript preserved
    assert m.minutes.summary == "- ship it"           # real minutes preserved
    assert m.minutes.action_items                      # parsed from actions
    assert m.diarization_available is False             # honest flag
    assert all(line.speaker == "UNKNOWN" for line in m.lines)
    assert m.num_speakers == 0
    assert m.stub is False


class _MarkdownClient:
    """Real-ish platform: markdown minutes + an action list with header + preamble."""

    s = _STUB_S

    def transcribe(self, audio):
        return {
            "text": "Roy: ship M2 Friday. Bot: ok, I will wire tests.",
            "segments": [{"start": 0.0, "end": 3.0, "text": "Roy: ship M2 Friday."}],
            "stub": False,
        }

    def diarize(self, audio, num_speakers=None):
        return {
            "segments": [{"speaker": "SPEAKER_00", "start": 0.0, "end": 3.0}],
            "num_speakers": 1,
            "stub": False,
        }

    def summarize(self, text, style="minutes", already_redacted=False):
        if style == "actions":
            return {
                "summary": "**Action Items**\n\nHere is the list:\n\n"
                "* **Bot:** wire the M2 tests\n* **Roy:** review on Friday",
                "stub": False,
            }
        return {"summary": "**Meeting Minutes**\n\n**Key Decisions**\n* Ship M2 on Friday", "stub": False}

    def extract_records(self, text, already_redacted=False):
        return {"decisions": [], "actions": [], "risks": []}


def test_pipeline_extracts_structured_minutes_from_markdown():
    m, _ = process_recorded_meeting(b"audio", _MarkdownClient(), title="Standup")
    assert m.minutes.summary.startswith("**Meeting Minutes**")          # raw markdown summary
    assert m.minutes.action_items == ["Bot: wire the M2 tests", "Roy: review on Friday"]  # robustly parsed
    assert m.stub is False


def test_pipeline_stub_produces_meeting():
    client = PlatformClient(Settings(dev_stub_mode=True))
    m, _ = process_recorded_meeting(b"12345", client, title="Standup", num_speakers=2)
    assert m.stub is True
    assert m.title == "Standup"
    assert len(m.lines) >= 2
    assert all(line.speaker.startswith("SPEAKER_") for line in m.lines)
    assert m.num_speakers >= 1
    assert m.minutes.summary
    assert len(m.minutes.action_items) >= 1
