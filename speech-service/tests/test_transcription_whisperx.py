"""Unit tests for the real (non-stub) WhisperX transcription backend.

WhisperX (faster-whisper + alignment) runs in-process, so we monkeypatch the
loader seam — no whisperx/torch install or model download in CI. The live path
is exercised only where whisperx + a local CT2 model are present.
"""

import pytest

from app import services
from app.config import Settings

WX_OPT = {
    "name": "whisper-large-v3",
    "backend": "whisperx",
    "model_id": "./models/whisper-large-v3-ct2",
}


def _real_settings(**over):
    base = dict(dev_stub_mode=False, require_auth=False)
    base.update(over)
    return Settings(**base)


async def test_whisperx_transcription_success(monkeypatch):
    captured = {}

    def fake_loader(model_id, settings):
        def _run(path, language):
            captured["model_id"] = model_id
            captured["language"] = language
            return {
                "segments": [
                    {"start": 0.0, "end": 1.5, "text": " kumusta"},
                    {"start": 1.6, "end": 3.0, "text": " mabuti"},
                ],
                "language": "tl",
            }

        return _run

    monkeypatch.setattr(services, "_load_whisperx_transcriber", fake_loader, raising=False)

    res = await services.transcribe(b"RIFFwav", dict(WX_OPT), "tl", _real_settings())

    assert res["stub"] is False
    assert res["model"] == "whisper-large-v3"
    assert res["text"] == "kumusta mabuti"
    assert [s["text"] for s in res["segments"]] == ["kumusta", "mabuti"]
    assert res["language"] == "tl"
    assert captured["model_id"] == "./models/whisper-large-v3-ct2"
    assert captured["language"] == "tl"


async def test_whisperx_backend_error_returns_503(monkeypatch):
    def fake_loader(model_id, settings):
        def _run(path, language):
            raise RuntimeError("ct2 model failed to load")

        return _run

    monkeypatch.setattr(services, "_load_whisperx_transcriber", fake_loader, raising=False)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(b"x", dict(WX_OPT), None, _real_settings())
    assert exc.value.status_code == 503
    assert "unavailable" in exc.value.detail


async def test_whisperx_missing_model_id_returns_503():
    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(b"x", {"name": "broken", "backend": "whisperx"}, None, _real_settings())
    assert exc.value.status_code == 503
    assert "model_id" in exc.value.detail


async def test_whisperlive_file_transcription_redirects_to_realtime():
    opt = {"name": "whisperlive", "backend": "whisperlive", "model_id": "large-v3"}
    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.transcribe(b"x", opt, None, _real_settings())
    assert exc.value.status_code == 503
    assert "realtime" in exc.value.detail.lower()
