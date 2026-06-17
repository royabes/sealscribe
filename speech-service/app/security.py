from fastapi import HTTPException, Request


def _extract_key(request: Request) -> str | None:
    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key")


async def require_client(request: Request) -> str:
    """Per-app client auth. No-op when require_auth is false."""
    settings = request.app.state.settings
    if not settings.require_auth:
        return "anonymous"
    key = _extract_key(request)
    allowed = settings.client_keys()
    if settings.admin_api_key:
        allowed = allowed | {settings.admin_api_key}
    if key and key in allowed:
        return key
    raise HTTPException(status_code=401, detail="invalid or missing API key")


async def require_admin(request: Request) -> str:
    """Admin auth for model management. Always required regardless of require_auth."""
    settings = request.app.state.settings
    if not settings.admin_api_key:
        raise HTTPException(status_code=403, detail="admin API key not configured")
    key = _extract_key(request)
    if key != settings.admin_api_key:
        raise HTTPException(status_code=403, detail="admin API key required")
    return key
