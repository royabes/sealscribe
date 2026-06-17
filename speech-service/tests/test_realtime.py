"""Unit tests for the WS /v1/realtime proxy logic.

The gateway forwards client audio to a realtime backend and relays the backend's
partial/final frames back. We inject a fake backend so the proxy logic is tested
without a WhisperLive server; the live path is covered by an opt-in test.
"""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import realtime_backend as rb
from app.config import Settings
from app.main import create_app

SRC_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.yaml"


class _FakeBackend:
    stub = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def feed(self, audio: bytes):
        return [{"text": f"heard {len(audio)}b", "stub": False}]

    async def finish(self):
        return {"text": "FINAL TRANSCRIPT", "stub": False}


def test_realtime_forwards_backend_frames(client, monkeypatch):
    from app import realtime_backend

    monkeypatch.setattr(
        realtime_backend, "make_realtime_backend", lambda model_opt, settings: _FakeBackend()
    )

    with client.websocket_connect("/v1/realtime") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["stub"] is False

        ws.send_bytes(b"abcd")
        partial = ws.receive_json()
        assert partial["type"] == "partial"
        assert partial["text"] == "heard 4b"  # relayed from the backend, not hardcoded

        ws.send_text("end")
        final = ws.receive_json()
        assert final["type"] == "final"
        assert final["text"] == "FINAL TRANSCRIPT"


def test_whisperlive_handshake_carries_tuning_config():
    """Anti-hallucination knobs (no_speech_thresh / clip_audio / vad_parameters) ride along in
    the WhisperLive handshake so silence isn't transcribed into phantom 'Bye.'/'Hi.' captions."""
    b = rb.WhisperLiveBackend("ws://x", "small", config={
        "no_speech_thresh": 0.3, "clip_audio": True, "vad_parameters": {"threshold": 0.6}})
    p = b._handshake_payload()
    assert p["model"] == "small" and p["use_vad"] is True
    assert p["no_speech_thresh"] == 0.3 and p["clip_audio"] is True
    assert p["vad_parameters"] == {"threshold": 0.6}


def test_make_realtime_backend_passes_whisperlive_tuning():
    settings = Settings(dev_stub_mode=False, require_auth=False,
                        whisperlive_endpoint="ws://x", models_config_path=str(SRC_CONFIG))
    b = rb.make_realtime_backend(
        {"backend": "whisperlive", "model_id": "small",
         "no_speech_thresh": 0.3, "clip_audio": True, "vad_parameters": {"threshold": 0.6}},
        settings)
    p = b._handshake_payload()
    assert p["no_speech_thresh"] == 0.3 and p["clip_audio"] is True
    # model-registry metadata keys must NOT leak into the WhisperLive handshake
    assert "backend" not in p and "notes" not in p


def test_realtime_missing_whisperlive_endpoint_errors():
    settings = Settings(
        dev_stub_mode=False,
        require_auth=False,
        whisperlive_endpoint=None,
        models_config_path=str(SRC_CONFIG),
    )
    client = TestClient(create_app(settings))

    with client.websocket_connect("/v1/realtime") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "WHISPERLIVE" in msg["detail"].upper()


# --- live speaker labels ------------------------------------------------------

def test_realtime_stub_partials_carry_speaker_labels(client):
    """Stub mode attaches live (flagged) speaker labels that change across turns."""
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # ready
        ws.send_bytes(b"aa")
        p1 = ws.receive_json()
        ws.send_bytes(b"bb")
        p2 = ws.receive_json()

    assert p1["speaker"] == "SPEAKER_00"
    assert p2["speaker"] == "SPEAKER_01"


def _stub_settings():
    return Settings(dev_stub_mode=True, require_auth=False, models_config_path=str(SRC_CONFIG))


def _real_settings():
    return Settings(dev_stub_mode=False, require_auth=False, models_config_path=str(SRC_CONFIG))


def test_make_live_diarizer_selection():
    # Stub mode → always a stub diarizer (labels demonstrated without a GPU).
    assert isinstance(rb.make_live_diarizer({"backend": "pyannote"}, _stub_settings()), rb.StubLiveDiarizer)
    # Real + batch backend → no live labels (use a high-accuracy post-pass instead).
    assert rb.make_live_diarizer({"backend": "pyannote"}, _real_settings()) is None
    # Real + streaming backend → a real streaming diarizer.
    d = rb.make_live_diarizer({"backend": "nemo", "model_id": "x"}, _real_settings())
    assert d is not None and d.stub is False


def test_realtime_sources_live_labels_from_realtime_diarization_capability(client, monkeypatch):
    """Live speaker labels come from the dedicated `realtime_diarization` capability,
    NOT the batch `diarization` one — so the high-accuracy pyannote post-pass default is
    left untouched while the live path runs the stable streaming (centroid) diarizer."""
    captured = {}

    def fake_make_live(model_opt, settings):
        captured["model_opt"] = model_opt
        return None  # captions-only; we only assert which capability fed the selector

    monkeypatch.setattr(rb, "make_realtime_backend", lambda m, s: _FakeBackend())
    monkeypatch.setattr(rb, "make_live_diarizer", fake_make_live)

    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()  # ready

    # the default config's realtime_diarization is the stable streaming backend, not pyannote
    assert captured["model_opt"]["backend"] == "centroid"


def test_streaming_diarizer_delegates_to_loaded_impl(monkeypatch):
    class _FakeImpl:
        def speaker_for(self, audio):
            return "SPEAKER_03"

    monkeypatch.setattr(rb, "_load_streaming_diarizer", lambda model_opt, settings: _FakeImpl())

    diarizer = rb.StreamingDiarizer({"backend": "nemo", "model_id": "x"}, _real_settings())

    async def run():
        async with diarizer:
            return await diarizer.speaker_for(b"chunk")

    assert asyncio.run(run()) == "SPEAKER_03"


def test_diart_streaming_diarizer_attempts_real_load():
    # diart isn't installed in CI → honest "not installed", not a "not implemented" stub.
    with pytest.raises(rb.RealtimeConfigError) as exc:
        rb._load_streaming_diarizer({"backend": "diart", "model_id": "x"}, _real_settings())
    msg = str(exc.value).lower()
    assert "diart" in msg
    assert "not yet implemented" not in msg
