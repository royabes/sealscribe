"""Per-app rate limiting + daily quotas → 429 via the error envelope."""

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
FILES = {"file": ("a.wav", b"x", "audio/wav")}


def _client(tmp_path, **over):
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC, cfg)
    base = dict(dev_stub_mode=True, models_config_path=str(cfg))
    base.update(over)
    return TestClient(create_app(Settings(**base)))


def test_rate_limit_returns_429(tmp_path):
    client = _client(tmp_path, rate_limit_per_minute=2)
    assert client.post("/v1/audio/transcriptions", files=FILES).status_code == 200
    assert client.post("/v1/audio/transcriptions", files=FILES).status_code == 200
    r = client.post("/v1/audio/transcriptions", files=FILES)
    assert r.status_code == 429
    err = r.json()["error"]
    assert err["type"] == "rate_limited"
    assert err["request_id"]


def test_daily_quota_returns_429(tmp_path):
    client = _client(tmp_path, daily_quota=1)
    assert client.post("/v1/audio/transcriptions", files=FILES).status_code == 200
    assert client.post("/v1/audio/transcriptions", files=FILES).status_code == 429


def test_rate_limit_disabled_by_default(client):
    for _ in range(5):
        assert client.post("/v1/audio/transcriptions", files=FILES).status_code == 200


def test_probes_not_rate_limited(tmp_path):
    client = _client(tmp_path, rate_limit_per_minute=1)
    for _ in range(3):
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200
