import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

SRC_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.yaml"


@pytest.fixture
def settings(tmp_path):
    cfg = tmp_path / "models.yaml"
    shutil.copy(SRC_CONFIG, cfg)
    return Settings(
        dev_stub_mode=True,
        models_config_path=str(cfg),
        require_auth=False,
        admin_api_key="test-admin-key",
    )


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))
