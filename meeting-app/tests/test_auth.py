"""Optional shared-secret HTTP Basic auth + same-origin realtime WS proxy.

meeting-app has no other access control and binds to all interfaces, so when exposed on a
LAN it MUST be gated. Auth is OFF (open) when access_token is unset (single-user/localhost)
and ON when it is set. /healthz stays open for health checks. The realtime WS proxy lets an
HTTPS page reach the ws:// gateway same-origin (no mixed content) and is auth-gated too."""
from base64 import b64encode

import pytest
from fastapi.testclient import TestClient

from app.gate import is_authorized
from app.config import Settings
from app.main import create_app


def _basic(pw, user="x"):
    return {"Authorization": "Basic " + b64encode(f"{user}:{pw}".encode()).decode()}


def _app(**kw):
    return TestClient(create_app(Settings(dev_stub_mode=True, db_path=":memory:", **kw)))


# --- pure function ---

def test_is_authorized_disabled_when_no_token():
    assert is_authorized(None, None) is True
    assert is_authorized("", "whatever") is True


def test_is_authorized_requires_matching_basic_password():
    assert is_authorized("s3cret", None) is False
    assert is_authorized("s3cret", "Bearer s3cret") is False          # not Basic
    assert is_authorized("s3cret", "Basic " + b64encode(b"u:wrong").decode()) is False
    assert is_authorized("s3cret", "Basic !!not-base64!!") is False    # malformed
    assert is_authorized("s3cret", "Basic " + b64encode(b"anyuser:s3cret").decode()) is True


# --- HTTP middleware ---

def test_routes_open_when_token_unset():
    assert _app().get("/meetings").status_code == 200   # back-compat: no auth by default


def test_routes_require_auth_when_token_set():
    c = _app(access_token="s3cret")
    r = c.get("/meetings")
    assert r.status_code == 401
    assert r.headers.get("WWW-Authenticate", "").lower().startswith("basic")
    assert c.get("/meetings", headers=_basic("s3cret")).status_code == 200
    assert c.get("/meetings", headers=_basic("nope")).status_code == 401


def test_healthz_is_exempt_from_auth():
    assert _app(access_token="s3cret").get("/healthz").status_code == 200


# --- realtime WS proxy bootstrap ---

def test_healthz_advertises_same_origin_ws_when_proxying():
    assert _app(realtime_proxy=True).get("/healthz").json()["realtime_ws"] == "/v1/realtime"
    direct = _app(realtime_proxy=False, realtime_ws_url="ws://gw:8085/v1/realtime")
    assert direct.get("/healthz").json()["realtime_ws"] == "ws://gw:8085/v1/realtime"


def test_ws_proxy_rejects_unauthenticated_connection():
    c = _app(access_token="s3cret", realtime_proxy=True)
    with pytest.raises(Exception):           # handshake denied before any upstream connect
        with c.websocket_connect("/v1/realtime"):
            pass
