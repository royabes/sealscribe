from fastapi import APIRouter, Depends, Request

from app import services
from app.schemas import SummarizeRequest
from app.security import require_client
from app.validation import require_text

router = APIRouter()


@router.post("/v1/summarize")
async def create_summary(
    request: Request,
    body: SummarizeRequest,
    _: str = Depends(require_client),
):
    reg = request.app.state.registry
    settings = request.app.state.settings
    model_opt = reg.active("summarization")
    return await services.summarize(require_text(body.text, "text"), body.style, model_opt, settings)
