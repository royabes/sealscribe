from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app import services
from app.security import require_client
from app.validation import read_audio

router = APIRouter()


@router.post("/v1/meetings")
async def process_meeting(
    request: Request,
    file: UploadFile = File(...),
    num_speakers: int | None = Form(None),
    style: str = Form("minutes"),
    _: str = Depends(require_client),
):
    """Recorded-meeting flow: a single audio file → diarized transcript
    ("who said what") + an AI summary (minutes / summary / action items)."""
    registry = request.app.state.registry
    settings = request.app.state.settings
    audio = await read_audio(file, settings)
    return await services.process_recorded_meeting(
        audio, registry, settings, num_speakers=num_speakers, style=style
    )
