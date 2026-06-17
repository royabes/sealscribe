"""privacy-gateway — a standalone, local PII-redaction service.

Any app that talks to an external API or a frontier model calls this to redact PII
to reversible on-prem placeholders, sends only the redacted text out, and restores
the real values locally on the way back. Stateless engine; clients pass their own
dictionary (custom_terms). The placeholder→PII mapping never leaves the box.
"""

import uuid

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app import __version__, service
from app.config import Settings, get_settings
from app.redaction.store import RedactionStore
from app.schemas import RedactRequest, RestoreRequest
from app.security import require_client


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="privacy-gateway",
        version=__version__,
        description=(
            "Local PII redaction service: reversible redact/restore around external "
            "and frontier-model calls. Stateless; the mapping stays on-prem."
        ),
    )
    app.state.settings = settings
    app.state.store = RedactionStore(ttl_seconds=settings.mapping_ttl_seconds)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        resp = await call_next(request)
        resp.headers["X-Request-ID"] = request.state.request_id
        return resp

    @app.exception_handler(HTTPException)
    async def envelope(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {
                "message": exc.detail,
                "type": "backend_unavailable" if exc.status_code == 503 else "error",
                "code": exc.status_code,
                "request_id": getattr(request.state, "request_id", None),
            }},
        )

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "service": "privacy-gateway", "version": __version__}

    @app.get("/readyz")
    async def readyz():
        import importlib.util

        ner_ready = (
            settings.dev_stub_mode
            or not settings.ner_model
            or importlib.util.find_spec("span_marker") is not None
        )
        return {"status": "ready", "dev_stub_mode": settings.dev_stub_mode, "ner_configured": ner_ready}

    @app.post("/v1/redact")
    async def do_redact(request: Request, body: RedactRequest, _: str = Depends(require_client)):
        return await service.redact(
            body.text, settings, request.app.state.store,
            entities=body.entities, mode=body.mode, reversible=body.reversible,
            score_threshold=body.score_threshold, custom_terms=body.custom_terms,
            return_mapping=body.return_mapping,
        )

    @app.post("/v1/redact/restore")
    async def do_restore(request: Request, body: RestoreRequest, _: str = Depends(require_client)):
        return await service.restore(body.mapping_id, body.text, request.app.state.store)

    return app


app = create_app()
