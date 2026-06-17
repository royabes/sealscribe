"""Uniform JSON error envelope across all routes.

Every error response is `{"error": {message, type, code[, request_id, details]}}` —
stable and close to the OpenAI error shape so stock SDK clients can read it. The
`request_id` is whatever the observability middleware assigned to the request.
"""

from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

_TYPE_BY_STATUS = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    422: "validation_error",
    429: "rate_limited",
    501: "not_implemented",
    503: "backend_unavailable",
}


def error_response(status_code: int, message: str, request, **extra) -> JSONResponse:
    default_type = "error" if status_code < 500 else "internal_error"
    err = {
        "message": message,
        "type": _TYPE_BY_STATUS.get(status_code, default_type),
        "code": status_code,
    }
    request_id = getattr(getattr(request, "state", None), "request_id", None)
    if request_id:
        err["request_id"] = request_id
    err.update(extra)
    response = JSONResponse(status_code=status_code, content={"error": err})
    if request_id:
        # Stamp the header here too so even 500s (built inside ServerErrorMiddleware,
        # below the gateway middleware) carry the correlation id.
        response.headers["X-Request-ID"] = request_id
    return response


async def _http_exception(request, exc: StarletteHTTPException) -> JSONResponse:
    response = error_response(exc.status_code, str(exc.detail), request)
    if getattr(exc, "headers", None):
        response.headers.update(exc.headers)
    return response


async def _validation_exception(request, exc: RequestValidationError) -> JSONResponse:
    return error_response(
        422, "request validation failed", request, details=jsonable_encoder(exc.errors())
    )


async def _unhandled_exception(request, exc: Exception) -> JSONResponse:
    return error_response(500, "internal server error", request)


def install_error_handlers(app) -> None:
    app.add_exception_handler(StarletteHTTPException, _http_exception)
    app.add_exception_handler(RequestValidationError, _validation_exception)
    app.add_exception_handler(Exception, _unhandled_exception)
