def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_create_list_get_meeting(client):
    files = {"file": ("a.wav", b"12345", "audio/wav")}
    r = client.post("/meetings", files=files, data={"title": "Demo", "num_speakers": "2"})
    assert r.status_code == 200
    m = r.json()
    assert m["stub"] is True
    assert m["title"] == "Demo"
    assert len(m["lines"]) >= 2
    assert m["minutes"]["summary"]

    mid = m["id"]
    g = client.get(f"/meetings/{mid}")
    assert g.status_code == 200
    assert g.json()["id"] == mid

    lst = client.get("/meetings").json()
    assert any(x["id"] == mid for x in lst)


def test_get_missing_meeting_404(client):
    assert client.get("/meetings/nope").status_code == 404
