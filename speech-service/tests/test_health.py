def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_healthz_version_matches_openapi(client):
    from app import __version__

    health_version = client.get("/healthz").json()["version"]
    openapi_version = client.get("/openapi.json").json()["info"]["version"]
    assert health_version == openapi_version == __version__


def test_list_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    data = r.json()["data"]
    caps = {m["capability"] for m in data}
    assert {"transcription", "diarization", "summarization", "tts"} <= caps
    # exactly one active transcription model
    actives = [m for m in data if m["capability"] == "transcription" and m["active"]]
    assert len(actives) == 1
