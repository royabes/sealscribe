from typing import Any

from pydantic import BaseModel


class TranscriptionResponse(BaseModel):
    text: str
    model: str
    language: str | None = None
    stub: bool = False
    segments: list[dict[str, Any]] | None = None


class DiarizationSegment(BaseModel):
    speaker: str
    start: float
    end: float
    text: str | None = None


class DiarizationResponse(BaseModel):
    segments: list[DiarizationSegment]
    num_speakers: int
    model: str
    stub: bool = False


class SummarizeRequest(BaseModel):
    text: str
    style: str = "minutes"  # minutes | summary | actions


class SummarizeResponse(BaseModel):
    summary: str
    model: str
    stub: bool = False


class SpeechRequest(BaseModel):
    input: str
    model: str | None = None              # optional TTS model override (else active)
    voice: str | None = None
    response_format: str = "wav"          # wav | mp3 | opus | flac | pcm
    expression: str | None = None         # emotion/expression tag (e.g. "cheerful", "<laugh>")
    reference_audio: str | None = None    # base64 reference clip for voice cloning
    speed: float = 1.0


class SetActiveRequest(BaseModel):
    active: str
