"""Optional shared-secret HTTP Basic access gate.

Disabled (every route open) when ``access_token`` is unset — the single-user / localhost
default. meeting-app has no other access control and binds to all interfaces, so set
MEETING_ACCESS_TOKEN before exposing it on a network. Any username is accepted; the password
must equal the token (constant-time compare). Browser-native: the browser caches the
credential and re-sends it on every request AND the same-origin WebSocket handshake, so no
UI changes are needed."""
import base64
import binascii
import hmac


def is_authorized(access_token, authorization: str | None) -> bool:
    """True if the gate is disabled (no token) or the Basic password matches the token."""
    if not access_token:
        return True
    if not authorization or authorization[:6].lower() != "basic ":
        return False
    try:
        decoded = base64.b64decode(authorization[6:].strip(), validate=True).decode("utf-8", "replace")
    except (binascii.Error, ValueError):
        return False
    _user, sep, password = decoded.partition(":")
    if not sep:
        return False
    return hmac.compare_digest(password, access_token)
