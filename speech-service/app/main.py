from fastapi import FastAPI

from app import __version__, blackwell_patch
from app.config import Settings, get_settings
from app.errors import install_error_handlers
from app.observability import install_observability
from app.ratelimit import install_rate_limiting
from app.registry import ModelRegistry
from app.routers import (
    admin,
    conversation,
    diarization,
    health,
    meetings,
    realtime,
    speech,
    summarization,
    transcription,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    # Opt-in Blackwell/sm_121 shim for the in-process pyannote backend (no-op unless
    # SPEECH_FORCE_SM90=1 and torch is present). Must run before pyannote imports torch.
    blackwell_patch.apply()
    app = FastAPI(
        title="speech-service",
        version=__version__,
        description=(
            "Local multi-user speech platform: transcription, diarization, "
            "summarization, recorded-meeting flow, 1:1 conversation, real-time "
            "streaming, and TTS — behind a stable OpenAI-compatible API. Errors "
            "use a uniform JSON envelope; responses carry an X-Request-ID."
        ),
    )
    app.state.settings = settings
    app.state.registry = ModelRegistry(settings.models_config_path)
    # Order matters: rate-limit middleware is registered first so the observability
    # middleware (registered next) wraps it — request_id is set before any 429.
    install_rate_limiting(app)
    install_observability(app)
    install_error_handlers(app)
    for module in (
        health,
        transcription,
        diarization,
        summarization,
        meetings,
        conversation,
        speech,
        realtime,
        admin,
    ):
        tag = module.__name__.rsplit(".", 1)[-1]
        app.include_router(module.router, tags=[tag])
    return app


app = create_app()
