"""OpenAPI spec stays current: all HTTP endpoints present and tagged."""

ENDPOINTS = [
    "/healthz",
    "/v1/models",
    "/v1/audio/transcriptions",
    "/v1/diarize",
    "/v1/summarize",
    "/v1/meetings",
    "/v1/conversation",
    "/v1/audio/speech",
]


def test_openapi_lists_all_http_endpoints(client):
    spec = client.get("/openapi.json").json()
    paths = spec["paths"]
    for endpoint in ENDPOINTS:
        assert endpoint in paths, f"{endpoint} missing from OpenAPI"
    assert spec["info"]["title"] == "speech-service"


def test_openapi_endpoints_are_tagged(client):
    spec = client.get("/openapi.json").json()
    op = spec["paths"]["/v1/audio/transcriptions"]["post"]
    assert "transcription" in op.get("tags", [])
    speech_op = spec["paths"]["/v1/audio/speech"]["post"]
    assert "speech" in speech_op.get("tags", [])
