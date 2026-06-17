"""1:1 voice-conversation turn: STT -> LLM reply (-> TTS when available).

This is the engine a Pipecat/LiveKit loop orchestrates: audio in -> transcript ->
LLM reply text. The spoken reply (TTS) is pending the M6 TTS module, so reply_audio
is None for now. Runs in stub mode; the real LLM call is mocked.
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


def _real_settings():
    return Settings(
        dev_stub_mode=False,
        require_auth=False,
        vllm_endpoint="http://localhost:8002",
        models_config_path=str(SRC_CONFIG),
    )


async def test_conversation_stub_flow():
    r = await services.converse(b"RIFFwav", _registry(), _stub_settings())

    assert r["stub"] is True
    assert "stub transcription" in r["user_text"]
    assert r["reply"].startswith("[stub reply")
    assert isinstance(r["reply_audio"], str) and r["reply_audio"]  # base64 stub audio (TTS wired)
    assert r["reply_audio_stub"] is True  # flagged: the audio is stub silence
    assert set(r["models"]) == {"transcription", "llm"}


async def test_conversation_real_uses_llm(monkeypatch):
    async def fake_transcribe(audio, opt, lang, settings):
        return {"text": "kumusta", "model": "whisper-large-v3", "stub": False}

    async def fake_chat(messages, opt, settings):
        return "Mabuti! Ikaw?"

    monkeypatch.setattr(services, "transcribe", fake_transcribe)
    monkeypatch.setattr(services, "_vllm_chat", fake_chat)

    r = await services.converse(b"x", _registry(), _real_settings())

    assert r["user_text"] == "kumusta"
    assert r["reply"] == "Mabuti! Ikaw?"
    assert r["stub"] is False  # transcription + LLM reply are real
    # ...but the default active TTS is the stub engine, surfaced separately:
    assert r["reply_audio_stub"] is True


def test_conversation_endpoint_stub(client):
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    res = client.post("/v1/conversation", files=files)
    assert res.status_code == 200
    body = res.json()
    assert body["stub"] is True
    assert "user_text" in body and "reply" in body
