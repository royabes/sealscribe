from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from app import services
from app.security import require_client
from app.validation import read_audio

router = APIRouter()


@router.post("/v1/diarize")
async def create_diarization(
    request: Request,
    file: UploadFile = File(...),
    num_speakers: int | None = Form(None, ge=1),
    min_speakers: int | None = Form(None, ge=1),
    max_speakers: int | None = Form(None, ge=1),
    _: str = Depends(require_client),
):
    # Bad client input is a 422, not a backend 503 (and we reject it before paying
    # the model-load cost). ge=1 is enforced by FastAPI above.
    if min_speakers and max_speakers and min_speakers > max_speakers:
        raise HTTPException(
            status_code=422,
            detail=f"min_speakers ({min_speakers}) cannot exceed max_speakers ({max_speakers})",
        )
    reg = request.app.state.registry
    settings = request.app.state.settings
    model_opt = reg.active("diarization")
    audio = await read_audio(file, settings)
    return await services.diarize(
        audio, model_opt, num_speakers, settings, min_speakers, max_speakers
    )
