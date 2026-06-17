from fastapi import APIRouter, Request

from app import __version__

router = APIRouter()


@router.get("/healthz")
async def healthz():
    return {"status": "ok", "service": "speech-service", "version": __version__}


def _backend_configured(capability: str, model_opt: dict, settings) -> bool:
    """Whether the active model's backend has what it needs to serve real requests."""
    backend = model_opt.get("backend")
    if backend == "stub":
        return True
    if backend == "vllm":
        endpoint = settings.tts_endpoint if capability == "tts" else settings.vllm_endpoint
        return bool(model_opt.get("endpoint") or endpoint)
    if backend == "whisperlive":
        return bool(settings.whisperlive_endpoint)
    if backend == "pyannote":
        return bool(settings.pyannote_hf_token)
    # In-process libs (whisperx, kokoro, diart, nemo): installable on the host.
    return True


@router.get("/readyz")
async def readyz(request: Request):
    """Readiness: the app can serve; per-capability `configured` shows which active
    backends are wired (real) vs would 503. Stub mode reports everything configured."""
    reg = request.app.state.registry
    settings = request.app.state.settings
    capabilities = {}
    for cap in reg.capabilities():
        active = reg.active(cap)
        capabilities[cap] = {
            "active": active["name"],
            "backend": active.get("backend"),
            "configured": settings.dev_stub_mode or _backend_configured(cap, active, settings),
        }
    return {
        "status": "ready",
        "dev_stub_mode": settings.dev_stub_mode,
        "capabilities": capabilities,
    }


@router.get("/v1/models")
async def list_models(request: Request):
    """OpenAI-style model list, annotated with capability + active flag."""
    reg = request.app.state.registry
    data = []
    for cap in reg.capabilities():
        c = reg.capability(cap)
        active = c.get("active")
        for name, opt in (c.get("options") or {}).items():
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "capability": cap,
                    "backend": opt.get("backend"),
                    "active": name == active,
                }
            )
    return {"object": "list", "data": data}
