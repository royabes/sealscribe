"""Unit tests for the real (non-stub) vLLM summarization client.

Summarization reuses a vLLM-hosted instruct LLM via the OpenAI-compatible
`/v1/chat/completions` endpoint (e.g. qwen3-instruct on a GPU host). httpx is
mocked so no GPU / network is needed.
"""

import httpx
import pytest

from app import services
from app.config import Settings

SUM_OPT = {
    "name": "local-llm",
    "backend": "vllm",
    "model_id": "Qwen/Qwen3-8B-Instruct",
}


def _real_settings(**over):
    base = dict(dev_stub_mode=False, require_auth=False, vllm_endpoint="http://localhost:8002")
    base.update(over)
    return Settings(**base)


def _chat_response(url, content="- Decided to ship M2\n- Action: Roy to wire summarization"):
    return httpx.Response(
        200,
        json={"choices": [{"message": {"role": "assistant", "content": content}}]},
        request=httpx.Request("POST", url),
    )


async def test_vllm_summarize_success(monkeypatch):
    captured = {}

    async def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json")
        return _chat_response(url)

    monkeypatch.setattr(services, "_post", fake_post)

    result = await services.summarize(
        "Roy: let's ship M2. Bot: ok.", "minutes", dict(SUM_OPT), _real_settings()
    )

    assert result["summary"].startswith("- Decided to ship M2")
    assert result["model"] == "local-llm"
    assert result["stub"] is False

    # OpenAI-compatible chat-completions call carrying the model_id and transcript.
    assert captured["url"] == "http://localhost:8002/v1/chat/completions"
    assert captured["json"]["model"] == "Qwen/Qwen3-8B-Instruct"
    serialized = str(captured["json"]["messages"])
    assert "let's ship M2" in serialized


async def test_vllm_summarize_endpoint_override(monkeypatch):
    captured = {}

    async def fake_post(url, **kwargs):
        captured["url"] = url
        return _chat_response(url, "summary text")

    monkeypatch.setattr(services, "_post", fake_post)

    opt = {**SUM_OPT, "endpoint": "http://llm-box:9000"}
    result = await services.summarize("hello", "summary", opt, _real_settings())

    assert result["summary"] == "summary text"
    assert captured["url"] == "http://llm-box:9000/v1/chat/completions"


async def test_vllm_summarize_timeout_returns_503(monkeypatch):
    async def fake_post(url, **kwargs):
        raise httpx.TimeoutException("read timed out")

    monkeypatch.setattr(services, "_post", fake_post)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.summarize("x", "minutes", dict(SUM_OPT), _real_settings())
    assert exc.value.status_code == 503
    assert "unavailable" in exc.value.detail


async def test_vllm_summarize_malformed_response_returns_503(monkeypatch):
    async def fake_post(url, **kwargs):
        return httpx.Response(200, json={"unexpected": True}, request=httpx.Request("POST", url))

    monkeypatch.setattr(services, "_post", fake_post)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.summarize("x", "minutes", dict(SUM_OPT), _real_settings())
    assert exc.value.status_code == 503
    assert "unexpected" in exc.value.detail
