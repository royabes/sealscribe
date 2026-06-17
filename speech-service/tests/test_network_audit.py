"""Network audit (AC-7 / N1): the default/stub config makes ZERO external calls.

We replace the only outbound primitive (services._post) with a tripwire and
exercise every capability end to end. If any stub path reaches a real backend,
the tripwire fires and this test fails — guarding the local-only guarantee.
"""

from app import services

FILES = {"file": ("a.wav", b"12345", "audio/wav")}


def test_stub_config_makes_no_external_calls(client, monkeypatch):
    async def _tripwire(*args, **kwargs):
        raise AssertionError("external HTTP call attempted in stub/default config")

    monkeypatch.setattr(services, "_post", _tripwire)

    assert client.get("/healthz").status_code == 200
    assert client.get("/v1/models").status_code == 200
    assert client.post("/v1/audio/transcriptions", files=FILES).status_code == 200
    assert client.post("/v1/diarize", files=FILES, data={"num_speakers": "2"}).status_code == 200
    assert client.post("/v1/summarize", json={"text": "hi", "style": "minutes"}).status_code == 200
    assert client.post("/v1/meetings", files=FILES).status_code == 200
    assert client.post("/v1/conversation", files=FILES).status_code == 200
    assert client.post("/v1/audio/speech", json={"input": "hello"}).status_code == 200

    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"12345")
        assert ws.receive_json()["type"] == "partial"
        ws.send_text("end")
        assert ws.receive_json()["type"] == "final"
