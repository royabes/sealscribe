from fastapi import HTTPException, Request


def _client_key(request: Request) -> str | None:
    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key")


async def require_client(request: Request) -> str:
    settings = request.app.state.settings
    if not settings.require_auth:
        return "anonymous"
    key = _client_key(request)
    if not key or key not in settings.keys():
        raise HTTPException(status_code=401, detail="a valid API key is required")
    return key
