#!/usr/bin/env python3
"""Sample run of the recorded-meeting flow — no GPU needed.

Builds the app in dev stub mode, posts a tiny audio file to POST /v1/meetings,
and prints the diarized transcript ("who said what") plus the AI minutes. This
exercises transcribe -> diarize -> merge -> summarize end to end against the
stub backends.

    python scripts/sample_meeting.py
"""

import io
import struct
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

SRC_CONFIG = Path(__file__).resolve().parents[1] / "config" / "models.yaml"


def _silent_wav(seconds: int = 5, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<" + "h" * (rate * seconds), *([0] * rate * seconds)))
    return buf.getvalue()


def main() -> None:
    settings = Settings(
        dev_stub_mode=True, require_auth=False, models_config_path=str(SRC_CONFIG)
    )
    client = TestClient(create_app(settings))

    files = {"file": ("meeting.wav", _silent_wav(), "audio/wav")}
    resp = client.post("/v1/meetings", files=files, data={"style": "minutes", "num_speakers": "2"})
    resp.raise_for_status()
    result = resp.json()

    mode = "STUB" if result["stub"] else "REAL"
    print(f"=== Recorded meeting ({mode} backends) ===")
    print(f"models: {result['models']}")
    print(f"speakers: {result['num_speakers']}\n")

    print("--- Diarized transcript (who said what) ---")
    for seg in result["segments"]:
        speaker = seg.get("speaker") or "UNKNOWN"
        text = seg.get("text") or ""
        print(f"[{seg['start']:>5.1f}-{seg['end']:>5.1f}] {speaker}: {text}")

    print(f"\n--- Minutes ({result['style']}) ---")
    print(result["summary"])


if __name__ == "__main__":
    main()
