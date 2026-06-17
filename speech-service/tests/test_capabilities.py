def test_transcription_stub(client):
    files = {"file": ("a.wav", b"RIFF....WAVEdata....", "audio/wav")}
    r = client.post(
        "/v1/audio/transcriptions", files=files, data={"model": "whisper-large-v3"}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["stub"] is True
    assert body["model"] == "whisper-large-v3"
    assert "stub transcription" in body["text"]


def test_transcription_stub_has_segments(client):
    """Stub STT returns timestamped segments so the diarization-merge path is exercised."""
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/v1/audio/transcriptions", files=files, data={"model": "whisper-large-v3"})
    body = r.json()
    assert len(body["segments"]) >= 2
    assert all({"start", "end", "text"} <= set(s) for s in body["segments"])


def test_transcription_uses_active_when_model_omitted(client):
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/v1/audio/transcriptions", files=files)
    assert r.status_code == 200
    assert r.json()["model"] == "whisper-large-v3"  # active in config


def test_diarize_stub(client):
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/v1/diarize", files=files, data={"num_speakers": "2"})
    assert r.status_code == 200
    body = r.json()
    assert body["stub"] is True
    assert len(body["segments"]) >= 1


def test_summarize_stub(client):
    r = client.post("/v1/summarize", json={"text": "hello world", "style": "minutes"})
    assert r.status_code == 200
    assert r.json()["stub"] is True


def test_tts_returns_stub_audio(client):
    r = client.post("/v1/audio/speech", json={"input": "hi"})
    assert r.status_code == 200
    assert r.headers["x-speech-stub"] == "true"
    assert r.headers["content-type"].startswith("audio/")


def test_realtime_ws_stub(client):
    with client.websocket_connect("/v1/realtime") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        ws.send_bytes(b"12345")
        partial = ws.receive_json()
        assert partial["type"] == "partial"
        ws.send_text("end")
        final = ws.receive_json()
        assert final["type"] == "final"
