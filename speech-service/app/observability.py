"""Request IDs + structured request logging.

A single gateway middleware assigns each request an id (honoring an inbound
`X-Request-ID`), echoes it on the response, and emits one structured log record
per request. Errors carry the same id via the JSON error envelope.
"""

import json
import logging
import time
import uuid

logger = logging.getLogger("speech_service")

_LOG_FIELDS = ("request_id", "method", "path", "status", "duration_ms")


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        for field in _LOG_FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        return json.dumps(payload)


def setup_logging() -> None:
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    # propagate stays True so pytest caplog (and any root config) also sees records.


def new_request_id() -> str:
    return uuid.uuid4().hex


def install_observability(app) -> None:
    """Register the request-id + logging middleware (rate limiting is layered on
    by install_rate_limiting, which runs inside this same request scope)."""
    setup_logging()

    @app.middleware("http")
    async def _gateway(request, call_next):
        rid = request.headers.get("x-request-id") or new_request_id()
        request.state.request_id = rid
        start = time.perf_counter()
        status = 500  # default if call_next raises (unhandled → 500 below the gateway)
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            # `finally` so every request is access-logged, including unhandled 500s
            # (where call_next re-raises and the post-call code above never runs).
            logger.info(
                "request",
                extra={
                    "request_id": rid,
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                },
            )
