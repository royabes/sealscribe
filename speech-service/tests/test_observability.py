"""Request IDs + structured request logging."""

import logging
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from app import services
from app.config import Settings
from app.main import create_app

SRC = Path(__file__).resolve().parents[1] / "config" / "models.yaml"


def test_request_id_generated(client):
    r = client.get("/healthz")
    assert r.headers.get("X-Request-ID")


def test_request_id_echoed_from_header(client):
    r = client.get("/healthz", headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"


def test_request_is_logged_with_id(client, caplog):
    with caplog.at_level(logging.INFO, logger="speech_service"):
        client.get("/healthz", headers={"X-Request-ID": "rid-42"})
    records = [r for r in caplog.records if getattr(r, "request_id", None) == "rid-42"]
    assert records, "expected a structured log record carrying the request_id"
    rec = records[-1]
    assert rec.method == "GET"
    assert rec.path == "/healthz"
    assert rec.status == 200


def test_500_carries_request_id_header_and_is_logged(tmp_path, monkeypatch, caplog):
    """Unhandled errors must still echo X-Request-ID and emit one access-log line."""
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC, cfg)
    client = TestClient(
        create_app(Settings(dev_stub_mode=True, models_config_path=str(cfg))),
        raise_server_exceptions=False,
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(services, "transcribe", _boom)

    with caplog.at_level(logging.INFO, logger="speech_service"):
        r = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("a.wav", b"x", "audio/wav")},
            headers={"X-Request-ID": "boom-rid"},
        )

    assert r.status_code == 500
    assert r.json()["error"]["type"] == "internal_error"
    assert r.headers["X-Request-ID"] == "boom-rid"
    assert any(
        getattr(rec, "request_id", None) == "boom-rid" and getattr(rec, "status", None) == 500
        for rec in caplog.records
    ), "expected a 500 access-log record carrying the request_id"
