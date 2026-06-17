from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app import services
from app.security import require_client
from app.validation import read_audio, resolve_model

router = APIRouter()


@router.post("/v1/audio/transcriptions")
async def create_transcription(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(None),
    language: str | None = Form(None),
    _: str = Depends(require_client),
):
    """OpenAI-compatible transcription. `model` selects an option for the
    'transcription' capability; omit it to use the active model."""
    reg = request.app.state.registry
    settings = request.app.state.settings
    model_opt = resolve_model(reg, "transcription", model)
    audio = await read_audio(file, settings)
    return await services.transcribe(audio, model_opt, language, settings)
