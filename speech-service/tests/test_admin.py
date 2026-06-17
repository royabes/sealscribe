import yaml

ADMIN = {"Authorization": "Bearer test-admin-key"}


def test_switch_model_persists(client, settings):
    r = client.patch(
        "/admin/models/transcription", json={"active": "qwen3-asr"}, headers=ADMIN
    )
    assert r.status_code == 200
    assert r.json()["name"] == "qwen3-asr"

    # reflected in /v1/models
    data = client.get("/v1/models").json()["data"]
    active = [m for m in data if m["capability"] == "transcription" and m["active"]]
    assert active and active[0]["id"] == "qwen3-asr"

    # persisted to disk
    saved = yaml.safe_load(open(settings.models_config_path))
    assert saved["transcription"]["active"] == "qwen3-asr"


def test_switch_unknown_model_400(client):
    r = client.patch(
        "/admin/models/transcription", json={"active": "does-not-exist"}, headers=ADMIN
    )
    assert r.status_code == 400


def test_switch_unknown_capability_404(client):
    r = client.patch("/admin/models/nope", json={"active": "x"}, headers=ADMIN)
    assert r.status_code == 404


def test_admin_requires_key(client):
    r = client.patch("/admin/models/transcription", json={"active": "qwen3-asr"})
    assert r.status_code == 403


def test_diarization_switch_clears_pipeline_cache(client, monkeypatch):
    """Switching the active diarization model frees the old pyannote pipeline's VRAM;
    switching a different capability must not."""
    from app import services

    calls = {"n": 0}
    monkeypatch.setattr(
        services, "clear_diarization_pipeline_cache", lambda: calls.__setitem__("n", calls["n"] + 1)
    )

    r = client.patch(
        "/admin/models/diarization", json={"active": "pyannote-community-1"}, headers=ADMIN
    )
    assert r.status_code == 200
    assert calls["n"] == 1

    # A non-diarization switch must NOT clear the diarization pipeline cache.
    r2 = client.patch("/admin/models/transcription", json={"active": "qwen3-asr"}, headers=ADMIN)
    assert r2.status_code == 200
    assert calls["n"] == 1
