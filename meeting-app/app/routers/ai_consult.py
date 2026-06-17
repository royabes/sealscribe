"""AI consultant participant endpoints (Facilitator, M1).

POST /ai/consult        — advise on the current transcript window (text only).
GET  /ai/consult/config — {enabled} so the SPA hides the pane when unconfigured.

The brain runs client-side (meeting-app) and every frontier call goes through the
privacy-gateway redactor first; this router just maps consultant.consult's outcomes
to HTTP (ValueError -> 422, PlatformError -> 502, like create_meeting).
"""

from fastapi import APIRouter, Body, HTTPException, Request

from app import consultant
from app.platform_client import PlatformError

router = APIRouter()


def _enabled(s) -> bool:
    # usable only if opted in AND there's a brain to call (or we're in stub mode)
    return bool(s.consult_enabled and (s.dev_stub_mode or s.frontier_base_url))


@router.get("/ai/consult/config")
async def consult_config(request: Request):
    reg = getattr(request.app.state, "teams", None)
    teams = sorted(n for n in (reg.teams if reg else {}) if n != getattr(reg, "default", None))
    return {"enabled": _enabled(request.app.state.settings), "teams": teams}


@router.post("/ai/consult")
async def consult(request: Request, body: dict = Body(...)):
    s = request.app.state.settings
    if not s.consult_enabled:
        raise HTTPException(status_code=404, detail="AI consultant is not enabled")
    text = body.get("text") or ""
    if s.consult_window_chars and len(text) > s.consult_window_chars:
        text = text[-s.consult_window_chars:]  # keep the most recent window
    try:
        return consultant.consult(
            text, nudge=body.get("nudge"), voice=bool(body.get("voice")),
            settings=s, client=request.app.state.client,
            teams=getattr(request.app.state, "teams", None),
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PlatformError as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.post("/ai/advise")
async def advise(request: Request, body: dict = Body(...)):
    """Advisor private coaching on the current window (only the user sees it)."""
    s = request.app.state.settings
    if not s.consult_enabled:
        raise HTTPException(status_code=404, detail="AI participant is not enabled")
    text = body.get("text") or ""
    if s.consult_window_chars and len(text) > s.consult_window_chars:
        text = text[-s.consult_window_chars:]
    try:
        return consultant.advise(text, nudge=body.get("nudge"), settings=s,
                                 client=request.app.state.client)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PlatformError as e:
        raise HTTPException(status_code=502, detail=str(e))


@router.post("/ai/rewrite")
async def rewrite(request: Request, body: dict = Body(...)):
    """Advisor phrase-rewriter (soften / firm / question), redacted in transit."""
    s = request.app.state.settings
    if not s.consult_enabled:
        raise HTTPException(status_code=404, detail="AI participant is not enabled")
    try:
        return consultant.rewrite(body.get("text") or "", body.get("mode") or "soften",
                                  settings=s, client=request.app.state.client)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PlatformError as e:
        raise HTTPException(status_code=502, detail=str(e))
