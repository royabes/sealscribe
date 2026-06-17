"""On-box encryption for the per-meeting redaction map (redacted-at-rest).

AES-256-GCM with a fresh random nonce per write and AAD = meeting_id (binds ciphertext to
its row → a swapped/replayed row fails closed). The KEY lives OUTSIDE data/ (an env var, or
a 0600 keyfile under ~/.config) so a backup/copy of data/ can never grab key + ciphertext
together.

Threat model (honest): this protects COLD data — a stolen disk, db copy, or backup. It does
NOT protect against a live, same-uid box compromise (the key is in process memory).
"""

import base64
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_ENV = "MEETING_REDACTION_KEY"
_DEFAULT_KEYFILE = Path.home() / ".config" / "meeting-app" / "redaction.key"


def load_key(settings) -> tuple[bytes, str]:
    """Resolve the 32-byte key. Precedence: env (base64) > keyfile (0600, auto-generated
    OUTSIDE data/). Returns (key, source) — log the source so a 'key beside the db'
    misconfiguration is visible."""
    env = (getattr(settings, "redaction_key", None) or "").strip()
    if env:
        key = base64.b64decode(env)
        if len(key) != 32:
            raise ValueError(f"{_ENV} must be base64 of exactly 32 bytes")
        return key, "env"
    path = Path(getattr(settings, "redaction_keyfile", None) or _DEFAULT_KEYFILE)
    if path.exists():
        return base64.b64decode(path.read_text().strip()), f"keyfile:{path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    key = os.urandom(32)
    path.write_text(base64.b64encode(key).decode())
    os.chmod(path, 0o600)
    return key, f"keyfile:{path} (generated)"


def seal(key: bytes, meeting_id: str, plaintext: dict) -> tuple[bytes, bytes]:
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, json.dumps(plaintext).encode(), meeting_id.encode())
    return nonce, ct


def unseal(key: bytes, meeting_id: str, nonce: bytes, ct: bytes) -> dict:
    """Decrypt. FAIL-CLOSED: any failure (wrong key, tampered ciphertext, AAD mismatch)
    returns {} — never raises, never returns another meeting's data."""
    try:
        pt = AESGCM(key).decrypt(nonce, ct, meeting_id.encode())
        obj = json.loads(pt)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}
