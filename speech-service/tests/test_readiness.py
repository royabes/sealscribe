"""Readiness probe /readyz — reports per-capability backend configuration."""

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


def test_readyz_stub_all_configured(client):
    r = client.get("/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["dev_stub_mode"] is True
    assert body["capabilities"]["transcription"]["active"]
    assert all(c["configured"] for c in body["capabilities"].values())


def test_readyz_reports_unconfigured_backend(tmp_path):
    client = _client(tmp_path, dev_stub_mode=False)  # vllm active, no endpoint
    body = client.get("/readyz").json()
    assert body["dev_stub_mode"] is False
    assert body["capabilities"]["transcription"]["backend"] == "vllm"
    assert body["capabilities"]["transcription"]["configured"] is False


def test_readyz_configured_when_endpoint_set(tmp_path):
    client = _client(tmp_path, dev_stub_mode=False, vllm_endpoint="http://localhost:8000")
    body = client.get("/readyz").json()
    assert body["capabilities"]["transcription"]["configured"] is True
