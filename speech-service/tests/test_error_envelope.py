"""Uniform JSON error envelope: {"error": {message, type, code, request_id}}."""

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


def test_envelope_on_auth_error(tmp_path):
    client = _client(tmp_path, require_auth=True, api_keys="k")
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")})
    assert r.status_code == 401
    err = r.json()["error"]
    assert err["code"] == 401
    assert err["type"] == "unauthorized"
    assert isinstance(err["message"], str) and err["message"]
    assert err["request_id"]  # populated by the gateway middleware


def test_envelope_on_unknown_route(client):
    r = client.get("/v1/does-not-exist")
    assert r.status_code == 404
    assert r.json()["error"]["type"] == "not_found"


def test_envelope_on_validation_error(client):
    r = client.post("/v1/summarize", json={})  # missing required `text`
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == 422
    assert err["type"] == "validation_error"
    assert "details" in err
