from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _client(tmp_path, **overrides):
    import shutil
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "config" / "models.yaml"
    cfg = tmp_path / "models.yaml"
    shutil.copy(src, cfg)
    base = dict(dev_stub_mode=True, models_config_path=str(cfg))
    base.update(overrides)
    return TestClient(create_app(Settings(**base)))


def test_client_auth_enforced(tmp_path):
    client = _client(tmp_path, require_auth=True, api_keys="app1-key")
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    # no key -> 401
    assert client.post("/v1/audio/transcriptions", files=files).status_code == 401
    # valid key -> 200
    ok = client.post(
        "/v1/audio/transcriptions",
        files=files,
        headers={"Authorization": "Bearer app1-key"},
    )
    assert ok.status_code == 200


def test_comma_separated_bare_keys(tmp_path):
    """SPEECH_API_KEYS is bare comma-separated keys (one per app) — the format the
    deploy runbook documents. Any listed key authenticates."""
    client = _client(tmp_path, require_auth=True, api_keys="mk_live_xxx,wk_live_yyy")
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    for key in ("mk_live_xxx", "wk_live_yyy"):
        r = client.post(
            "/v1/audio/transcriptions", files=files, headers={"Authorization": f"Bearer {key}"}
        )
        assert r.status_code == 200, key
    bad = client.post(
        "/v1/audio/transcriptions", files=files, headers={"Authorization": "Bearer nope"}
    )
    assert bad.status_code == 401
