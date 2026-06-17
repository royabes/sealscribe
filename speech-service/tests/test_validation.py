"""Input validation / robustness: empty + oversized inputs are rejected cleanly."""

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC = Path(__file__).resolve().parents[1] / "config" / "models.yaml"


def _client(tmp_path, **over):
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC, cfg)
    base = dict(dev_stub_mode=True, models_config_path=str(cfg))
    base.update(over)
    return TestClient(create_app(Settings(**base)))


def test_empty_audio_returns_400(client):
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"", "audio/wav")})
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request"


def test_empty_audio_on_diarize_returns_400(client):
    r = client.post("/v1/diarize", files={"file": ("a.wav", b"", "audio/wav")})
    assert r.status_code == 400


def test_oversized_audio_returns_413(tmp_path):
    client = _client(tmp_path, max_upload_mb=1)
    big = b"x" * (1024 * 1024 + 16)
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", big, "audio/wav")})
    assert r.status_code == 413
    assert r.json()["error"]["type"] == "payload_too_large"


def test_empty_summarize_text_returns_400(client):
    r = client.post("/v1/summarize", json={"text": "   ", "style": "minutes"})
    assert r.status_code == 400


def test_empty_speech_input_returns_400(client):
    r = client.post("/v1/audio/speech", json={"input": ""})
    assert r.status_code == 400


def test_unknown_transcription_model_returns_400(client):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"12345", "audio/wav")},
        data={"model": "does-not-exist"},
    )
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request"


def test_unknown_tts_model_returns_400(client):
    r = client.post("/v1/audio/speech", json={"input": "hi", "model": "does-not-exist"})
    assert r.status_code == 400


def test_known_transcription_model_still_works(client):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"12345", "audio/wav")},
        data={"model": "whisper-large-v3"},
    )
    assert r.status_code == 200


def test_openai_standard_model_names_map_to_active(client):
    # OpenAI SDKs/clients (and tools like Voice Mode) send fixed names — `whisper-1`,
    # `tts-1` — that a local OpenAI-compatible gateway maps to its ACTIVE model, not a 400.
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"12345", "audio/wav")},
        data={"model": "whisper-1"},
    )
    assert r.status_code == 200
    assert client.post("/v1/audio/speech", json={"input": "hi", "model": "tts-1"}).status_code == 200
