import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request

from app import services
from app.schemas import SetActiveRequest
from app.security import require_admin

router = APIRouter()


@router.get("/admin/models")
async def get_all_models(request: Request, _: str = Depends(require_admin)):
    return request.app.state.registry.all()


@router.get("/admin/models/{capability}")
async def get_capability(request: Request, capability: str, _: str = Depends(require_admin)):
    try:
        return request.app.state.registry.capability(capability)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown capability '{capability}'")


@router.patch("/admin/models/{capability}")
async def set_active_model(
    request: Request,
    capability: str,
    body: SetActiveRequest,
    _: str = Depends(require_admin),
):
    reg = request.app.state.registry
    try:
        result = reg.set_active(capability, body.active)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown capability '{capability}'")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if capability == "diarization":
        # Free the previously loaded pyannote pipeline so the new model's weights
        # aren't held alongside the old one in the shared GPU memory. Off the event
        # loop — cuda.empty_cache() can briefly stall.
        await asyncio.to_thread(services.clear_diarization_pipeline_cache)
    return result
