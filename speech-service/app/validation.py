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


def resolve_model(registry, capability: str, requested: str | None) -> dict:
    """Resolve a per-request model override to a model option dict.

    Omitted → the active model. A non-empty but unknown name → 400 (rather than
    silently serving the active model), matching the admin path and OpenAI."""
    if not requested:
        return registry.active(capability)
    options = registry.capability(capability).get("options") or {}
    if requested not in options:
        raise HTTPException(
            status_code=400, detail=f"unknown model '{requested}' for {capability}"
        )
    return registry.option(capability, requested)
