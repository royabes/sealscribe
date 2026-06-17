"""User-editable redaction dictionary store (file-backed, seeded from a sample gazetteer).
meeting-app owns the dictionary; it's passed to the platform's /v1/redact as custom_terms."""

from pathlib import Path

from app.dictionary import DictionaryStore

GAZETTEER = Path(__file__).resolve().parents[1] / "app" / "gazetteer.sample.json"


def test_seeds_from_gazetteer(tmp_path):
    store = DictionaryStore(tmp_path / "dict.json", seed_path=GAZETTEER)
    entries = store.list()
    assert any(e["canonical"] == "Globex Corporation" for e in entries)
    assert all("id" in e and e.get("type") for e in entries)


def test_add_get_update_delete(tmp_path):
    store = DictionaryStore(tmp_path / "dict.json")
    e = store.add({"canonical": "Project Falcon", "type": "PROJECT"})
    assert e["id"] and e["type"] == "PROJECT" and e["enabled"] is True
    store.update(e["id"], {"enabled": False, "aliases": ["Falcon"]})
    got = store.get(e["id"])
    assert got["enabled"] is False and got["aliases"] == ["Falcon"]
    store.delete(e["id"])
    assert store.get(e["id"]) is None


def test_to_custom_terms_only_enabled(tmp_path):
    store = DictionaryStore(tmp_path / "dict.json")
    store.add({"canonical": "Acme Corp", "type": "COMPANY"})
    store.add({"canonical": "Disabled Co", "type": "COMPANY", "enabled": False})
    terms = store.to_custom_terms()
    cans = {t["canonical"] for t in terms}
    assert "Acme Corp" in cans and "Disabled Co" not in cans
    # wire form carries what the platform matcher needs
    assert all("canonical" in t and "type" in t for t in terms)


def test_persists_across_instances(tmp_path):
    p = tmp_path / "dict.json"
    DictionaryStore(p).add({"canonical": "Acme Corp", "type": "COMPANY"})
    assert any(e["canonical"] == "Acme Corp" for e in DictionaryStore(p).list())


# --- CRUD endpoints + redact wiring -------------------------------------------

def test_dictionary_crud_endpoints(client):
    seeded = client.get("/dictionary").json()
    assert any(e["canonical"] == "Globex Corporation" for e in seeded)  # gazetteer seed
    a = client.post("/dictionary", json={"canonical": "Project Falcon", "type": "PROJECT"})
    eid = a.json()["id"]
    assert a.status_code == 200 and a.json()["type"] == "PROJECT"
    u = client.patch(f"/dictionary/{eid}", json={"enabled": False})
    assert u.status_code == 200 and u.json()["enabled"] is False
    assert client.delete(f"/dictionary/{eid}").status_code == 200
    assert client.patch(f"/dictionary/{eid}", json={}).status_code == 404


def test_add_requires_canonical(client):
    assert client.post("/dictionary", json={"type": "COMPANY"}).status_code == 422


def test_redact_sends_dictionary_as_custom_terms(monkeypatch, tmp_path):
    import httpx

    from app import platform_client
    from app.config import Settings
    from app.platform_client import PlatformClient

    captured = {}

    def fake_post(url, **kw):
        captured["json"] = kw.get("json")
        return httpx.Response(200, json={"redacted_text": "x", "mapping_id": "rdx_1",
                                         "entities": [], "entity_count": 0, "stub": False},
                              request=httpx.Request("POST", "http://x"))

    monkeypatch.setattr(platform_client.httpx, "post", fake_post)
    store = DictionaryStore(tmp_path / "d.json")
    store.add({"canonical": "Acme Corp", "type": "COMPANY"})
    client = PlatformClient(Settings(dev_stub_mode=False, platform_base_url="http://p.test"), dictionary=store)
    client.redact("we met Acme Corp")
    terms = captured["json"].get("custom_terms")
    assert terms and any(t["canonical"] == "Acme Corp" for t in terms)
