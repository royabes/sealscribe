"""On-box encryption for the per-meeting redaction map (AES-256-GCM, AAD=meeting_id).
Fail-closed: wrong key / tampered ciphertext / AAD mismatch → {} (never a wrong name,
never raises). Key lives outside data/ (env or a 0600 keyfile)."""

import base64
import os

from app import crypto
from app.config import Settings


def test_seal_unseal_roundtrip_hides_name_in_ciphertext():
    key = os.urandom(32)
    nonce, ct = crypto.seal(key, "m1", {"<PERSON_1>": "Maria Santos"})
    assert crypto.unseal(key, "m1", nonce, ct) == {"<PERSON_1>": "Maria Santos"}
    assert b"Maria" not in ct and b"Santos" not in ct   # ciphertext reveals no name


def test_wrong_key_fails_closed():
    nonce, ct = crypto.seal(os.urandom(32), "m1", {"<PERSON_1>": "Maria"})
    assert crypto.unseal(os.urandom(32), "m1", nonce, ct) == {}   # empty, never raises


def test_aad_mismatch_fails_closed():
    key = os.urandom(32)
    nonce, ct = crypto.seal(key, "m1", {"<PERSON_1>": "Maria"})
    assert crypto.unseal(key, "m2", nonce, ct) == {}   # wrong meeting_id → fails closed


def test_load_key_from_env():
    s = Settings(redaction_key=base64.b64encode(b"k" * 32).decode())
    key, src = crypto.load_key(s)
    assert len(key) == 32 and src == "env"


def test_load_key_keyfile_autogen_0600_and_stable(tmp_path):
    kf = tmp_path / "sub" / "redaction.key"
    s = Settings(redaction_key=None, redaction_keyfile=str(kf))
    key, src = crypto.load_key(s)
    assert len(key) == 32 and kf.exists() and "keyfile" in src
    assert oct(kf.stat().st_mode)[-3:] == "600"        # not world/group readable
    assert crypto.load_key(s)[0] == key                # stable across loads
