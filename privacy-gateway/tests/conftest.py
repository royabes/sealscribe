import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings():
    return Settings(dev_stub_mode=True, require_auth=False)


@pytest.fixture
def client(settings):
    return TestClient(create_app(settings))
