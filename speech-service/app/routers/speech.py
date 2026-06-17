from fastapi import APIRouter, Depends, Request, Response

from app import services
from app.schemas import SpeechRequest
from app.security import require_client
from app.validation import require_text, resolve_model

router = APIRouter()

_MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "flac": "audio/flac",
    "pcm": "audio/L16",
}


@router.post("/v1/audio/speech")
async def create_speech(
    request: Request,
    body: SpeechRequest,
    _: str = Depends(require_client),
):
    """OpenAI-compatible TTS. Returns binary audio; `X-Speech-Stub: true` flags
    stub audio. When a real engine is active but unconfigured, returns a 503
    error envelope (not 501) — the contract is implemented, the backend isn't up."""
    reg = request.app.state.registry
    settings = request.app.state.settings
    model_opt = resolve_model(reg, "tts", body.model)

    result = await services.synthesize(
        require_text(body.input, "input"),
        model_opt,
        settings,
        voice=body.voice,
        response_format=body.response_format,
        expression=body.expression,
        reference_audio=body.reference_audio,
        speed=body.speed,
    )
    media_type = _MEDIA_TYPES.get(result["format"], "application/octet-stream")
    return Response(
        content=result["audio"],
        media_type=media_type,
        headers={"X-Speech-Stub": str(result["stub"]).lower(), "X-Model": result["model"]},
    )
