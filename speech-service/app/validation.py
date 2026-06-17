"""Shared input validation for the gateway routes.

Rejects empty/oversized audio (400 / 413) and empty text (400) with the uniform
error envelope, before any backend work happens.
"""

from fastapi import HTTPException, UploadFile


async def read_audio(file: UploadFile, settings) -> bytes:
    """Read an uploaded audio file, rejecting empty (400) or oversized (413) input."""
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="empty audio file")
    max_mb = getattr(settings, "max_upload_mb", 0)
    if max_mb and len(audio) > max_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"audio exceeds the {max_mb} MB upload limit"
        )
    return audio


def require_text(text: str, field: str = "input") -> str:
    """Reject empty / whitespace-only text (400)."""
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail=f"'{field}' must not be empty")
    return text


# OpenAI clients send fixed model names (e.g. "whisper-1", "tts-1"); a local OpenAI-compatible
# gateway maps those generic names to whatever it actually serves (the active model), so any
# off-the-shelf OpenAI SDK or tool just works without knowing our registry's option names.
_OPENAI_GENERIC_MODELS = {
    "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe",   # STT
    "tts-1", "tts-1-hd", "gpt-4o-mini-tts",                       # TTS
}


def resolve_model(registry, capability: str, requested: str | None) -> dict:
    """Resolve a per-request model override to a model option dict.

    Omitted → the active model. A real registry option → that option. A standard OpenAI model
    name (whisper-1 / tts-1 / …) → the active model (so OpenAI clients work). Any other unknown
    name → 400 (rather than silently serving the active model)."""
    if not requested:
        return registry.active(capability)
    options = registry.capability(capability).get("options") or {}
    if requested in options:
        return registry.option(capability, requested)
    if requested.lower() in _OPENAI_GENERIC_MODELS:
        return registry.active(capability)
    raise HTTPException(
        status_code=400, detail=f"unknown model '{requested}' for {capability}"
    )
