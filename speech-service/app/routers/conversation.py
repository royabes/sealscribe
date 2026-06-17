from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app import services
from app.security import require_client
from app.validation import read_audio

router = APIRouter()


@router.post("/v1/conversation")
async def conversation(
    request: Request,
    file: UploadFile = File(...),
    system: str | None = Form(None),
    _: str = Depends(require_client),
):
    """One voice-conversation turn: audio in -> transcript (`user_text`), LLM reply
    text (`reply`), and a synthesized spoken reply (`reply_audio` base64 +
    `reply_audio_format`; `reply_audio_stub` flags stub/silent audio). `reply_audio`
    is null only when no TTS backend is available. Real-time orchestration (VAD,
    barge-in, full-duplex) is handled by a Pipecat/LiveKit layer above this engine."""
    registry = request.app.state.registry
    settings = request.app.state.settings
    audio = await read_audio(file, settings)
    return await services.converse(audio, registry, settings, system=system)
