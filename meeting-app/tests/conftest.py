import base64
import os

# Set BEFORE importing app.main: main.py builds `app = create_app()` at import time, which
# would otherwise create a real data/meetings.db (and a real keyfile). Make both ephemeral.
os.environ.setdefault("MEETING_DB_PATH", ":memory:")
os.environ.setdefault("MEETING_REDACTION_KEY", base64.b64encode(b"t" * 32).decode())

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture(autouse=True)
def _ephemeral_db(monkeypatch):
    # Belt-and-suspenders: any Settings() built mid-test also gets the ephemeral DB
    # unless it explicitly passes db_path.
    monkeypatch.setenv("MEETING_DB_PATH", ":memory:")
    # A fixed test encryption key via env so crypto.load_key never writes a real keyfile.
    monkeypatch.setenv("MEETING_REDACTION_KEY", base64.b64encode(b"t" * 32).decode())


@pytest.fixture
def settings(tmp_path):
    return Settings(
        dev_stub_mode=True, platform_api_key=None,
        dictionary_path=str(tmp_path / "dict.json"),
    )


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))
