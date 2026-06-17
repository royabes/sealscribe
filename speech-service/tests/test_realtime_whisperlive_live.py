"""Opt-in live test for WS /v1/realtime against a real WhisperLive server.

Skipped unless SPEECH_WHISPERLIVE_ENDPOINT is set; if set but unreachable, the
gateway emits an error frame and the test skips (never fails the suite). Run with:

    SPEECH_WHISPERLIVE_ENDPOINT=ws://<host>:9090 pytest tests/test_realtime_whisperlive_live.py
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
ENDPOINT = os.environ.get("SPEECH_WHISPERLIVE_ENDPOINT")

pytestmark = pytest.mark.skipif(
    not ENDPOINT, reason="SPEECH_WHISPERLIVE_ENDPOINT not set"
)


def test_live_realtime_whisperlive_streams():
    settings = Settings(
        dev_stub_mode=False,
        require_auth=False,
        whisperlive_endpoint=ENDPOINT,
        models_config_path=str(SRC_CONFIG),
    )
    client = TestClient(create_app(settings))

    with client.websocket_connect("/v1/realtime") as ws:
        ready = ws.receive_json()
        if ready.get("type") == "error":
            pytest.skip(f"WhisperLive not reachable: {ready.get('detail')}")

        assert ready["type"] == "ready"
        assert ready["stub"] is False

        ws.send_bytes(b"\x00" * 32000)  # ~1s of 16kHz int16 silence
        ws.send_text("end")
        frame = ws.receive_json()
        assert frame["type"] in ("partial", "final")
        assert frame["stub"] is False
