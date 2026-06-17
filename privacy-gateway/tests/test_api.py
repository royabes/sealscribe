"""/v1/redact + /v1/redact/restore contract + auth.

CI runs the deterministic floor (regex + dictionary) end-to-end via stub mode; the
name NER is validated on-box. Honest contract: stub flagged, real backend without
the NER → 503, never a name-incomplete redaction.
"""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _real_client():
    return TestClient(create_app(Settings(dev_stub_mode=False, require_auth=False)))


def test_redact_stub_runs_deterministic_layer(client):
    r = client.post("/v1/redact", json={"text": "tawagan mo ako sa 0917 123 4567"})
    assert r.status_code == 200
    b = r.json()
    assert b["stub"] is True
    assert "0917 123 4567" not in b["redacted_text"]
    assert b["entity_count"] >= 1 and b["mapping_id"]


def test_return_mapping_inline_with_no_server_copy(client):
    """return_mapping=True hands the placeholder→value map back to the local caller and
    keeps NO server-side copy (the durable redacted-at-rest path: the gateway stays
    stateless; the client owns + encrypts the map)."""
    r = client.post("/v1/redact", json={"text": "tawagan ako sa 0917 123 4567", "return_mapping": True})
    assert r.status_code == 200
    b = r.json()
    assert b["mapping_id"] is None                                   # no server handle
    assert b["mapping"] and any("0917 123 4567" in v for v in b["mapping"].values())
    assert len(client.app.state.store._data) == 0                    # NO TTL copy retained


def test_redact_default_keeps_server_mapping_not_inline(client):
    """Default (frontier-sandbox) path unchanged: a server mapping_id, no inline map."""
    b = client.post("/v1/redact", json={"text": "call 0917 123 4567"}).json()
    assert b["mapping_id"] and b.get("mapping") is None


def test_canadian_round_trip(client):
    text = "SIN 046 454 286, call +1 416-555-0132, K1A 0T6"
    b = client.post("/v1/redact", json={"text": text}).json()
    assert "046 454 286" not in b["redacted_text"] and "K1A 0T6" not in b["redacted_text"]
    rr = client.post("/v1/redact/restore",
                     json={"mapping_id": b["mapping_id"], "text": b["redacted_text"]}).json()
    assert rr["text"] == text and rr["missing_placeholders"] == []


def test_custom_terms_company_and_project(client):
    b = client.post("/v1/redact", json={
        "text": "met Acme Petroleum about Project Falcon",
        "custom_terms": [
            {"canonical": "Acme Petroleum", "type": "COMPANY"},
            {"canonical": "Project Falcon", "type": "PROJECT"},
        ],
    }).json()
    assert "Acme Petroleum" not in b["redacted_text"] and "Project Falcon" not in b["redacted_text"]
    assert "<COMPANY_1>" in b["redacted_text"] and "<PROJECT_1>" in b["redacted_text"]


def test_real_backend_without_ner_returns_503():
    r = _real_client().post("/v1/redact", json={"text": "Si Maria sa Maynila"})
    assert r.status_code == 503


def test_restore_unknown_mapping_404(client):
    assert client.post("/v1/redact/restore", json={"mapping_id": "rdx_x", "text": "y"}).status_code == 404


def test_empty_text_422(client):
    assert client.post("/v1/redact", json={"text": "  "}).status_code == 422


def test_auth_enforced():
    c = TestClient(create_app(Settings(dev_stub_mode=True, require_auth=True, api_keys="k1,k2")))
    assert c.post("/v1/redact", json={"text": "x"}).status_code == 401
    assert c.post("/v1/redact", json={"text": "x"}, headers={"Authorization": "Bearer k1"}).status_code == 200
