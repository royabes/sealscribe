"""Opt-in live summarization test against a real vLLM-hosted LLM.

Skipped unless SPEECH_VLLM_ENDPOINT is set; if the backend is unreachable the
gateway returns 503 and the test skips. Run with:

    SPEECH_VLLM_ENDPOINT=http://<host>:8002 pytest tests/test_summarization_live.py
"""

import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
ENDPOINT = os.environ.get("SPEECH_VLLM_ENDPOINT")

pytestmark = pytest.mark.skipif(not ENDPOINT, reason="SPEECH_VLLM_ENDPOINT not set")


def test_live_summarization_returns_text(tmp_path):
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC, cfg)
    settings = Settings(
        dev_stub_mode=False,
        require_auth=False,
        vllm_endpoint=ENDPOINT,
        models_config_path=str(cfg),
    )
    client = TestClient(create_app(settings))

    r = client.post(
        "/v1/summarize",
        json={"text": "Roy: let's ship M2. Bot: sounds good, I'll wire it.", "style": "minutes"},
    )
    if r.status_code == 503:
        pytest.skip(f"summarization backend unavailable: {r.json()}")

    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["summary"], str) and body["stub"] is False
