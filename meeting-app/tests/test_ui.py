"""The self-contained web UI is served at / without shadowing the JSON API."""


def test_serves_ui_at_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Meetings" in r.text  # the SPA shell rendered


def test_ui_mount_does_not_shadow_api(client):
    # The StaticFiles mount at "/" is added after the routers, so the JSON API wins.
    assert client.get("/healthz").status_code == 200
    assert client.get("/meetings").status_code == 200  # list endpoint, not a static file
