"""Backend dispatch (async).

In dev_stub_mode (or when a model's backend is "stub"), every capability returns
explicit, **flagged** stub data (`"stub": true`) so the full API works without GPUs.
Real backends are reached without blocking the event loop: HTTP backends (vLLM,
WhisperLive) go through an async httpx client; in-process ML libs (pyannote,
WhisperX, Kokoro) are offloaded to a worker thread. Anything unconfigured raises a
clear 503 so nothing silently fakes a result in production mode.
"""

import asyncio
import base64
import io
import struct
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import httpx
from fastapi import HTTPException


class BackendNotConfigured(HTTPException):
    def __init__(self, detail: str):
        super().__init__(status_code=503, detail=detail)


def _stub_enabled(settings, model_opt: dict) -> bool:
    return settings.dev_stub_mode or model_opt.get("backend") == "stub"


# Generous read budget for long audio (httpx's 5s default would falsely time out);
# short connect so an unreachable backend fails fast rather than hanging.
_VLLM_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


async def _post(url: str, **kwargs) -> httpx.Response:
    """Async HTTP POST seam (one place to mock in tests / pool connections later)."""
    async with httpx.AsyncClient() as client:
        return await client.post(url, **kwargs)


# --- transcription ------------------------------------------------------------


def _split_wav_windows(audio: bytes, window_s: float) -> list[tuple[float, bytes]] | None:
    """Split a PCM WAV into ``window_s``-second windows.

    Returns ``[(offset_seconds, wav_bytes), ...]`` (each a self-contained WAV), or
    ``None`` if ``audio`` isn't a readable PCM WAV — the caller then falls back to a
    single-shot request rather than crashing on an unexpected/compressed format.
    """
    try:
        with wave.open(io.BytesIO(audio), "rb") as w:
            nchannels, sampwidth, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            nframes = w.getnframes()
            frames = w.readframes(nframes)
    except (wave.Error, EOFError, struct.error):
        return None
    if not rate or not nframes:
        return None
    win_frames = max(1, int(window_s * rate))
    frame_bytes = sampwidth * nchannels
    windows: list[tuple[float, bytes]] = []
    for start in range(0, nframes, win_frames):
        chunk = frames[start * frame_bytes : (start + win_frames) * frame_bytes]
        buf = io.BytesIO()
        with wave.open(buf, "wb") as ww:
            ww.setnchannels(nchannels)
            ww.setsampwidth(sampwidth)
            ww.setframerate(rate)
            ww.writeframes(chunk)
        windows.append((start / rate, buf.getvalue()))
    return windows


async def _transcribe_one_vllm(
    url: str, model_id: str, audio: bytes, language: str | None, model_opt: dict, settings
) -> dict:
    """One vLLM /v1/audio/transcriptions call → normalized result dict."""
    files = {"file": ("audio", audio, "application/octet-stream")}
    # verbose_json returns segment timestamps, needed to merge with diarization.
    data = {"model": model_id, "response_format": "verbose_json"}
    if language and language != "auto":
        data["language"] = language
    timeout = httpx.Timeout(getattr(settings, "vllm_timeout_s", 120.0), connect=10.0)
    try:
        resp = await _post(url, files=files, data=data, timeout=timeout)
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        # A 400 here is almost always vLLM's per-request audio size cap (~25 MB): the
        # gateway auto-chunks PCM WAV, but a compressed format can't be split, so say so.
        if exc.response.status_code == 400:
            raise BackendNotConfigured(
                "vllm rejected the audio (likely over its per-request size limit ~25 MB). "
                "Long audio must be PCM WAV so the gateway can chunk it; re-encode compressed "
                "formats to WAV or send a shorter clip."
            ) from exc
        raise BackendNotConfigured(f"vllm transcription backend error: {exc}") from exc
    except httpx.HTTPError as exc:
        # Timeout or connection failure → 503 upstream error.
        raise BackendNotConfigured(f"vllm transcription backend unavailable: {exc}") from exc
    payload = resp.json()
    result = {
        "text": payload.get("text", ""),
        "model": model_opt["name"],
        "language": language or "auto",
        "stub": False,
    }
    segments = payload.get("segments")
    if segments:
        result["segments"] = [
            {"start": float(s["start"]), "end": float(s["end"]), "text": s.get("text", "")}
            for s in segments
        ]
    return result


async def _transcribe_windows_vllm(
    url: str, model_id: str, windows: list[tuple[float, bytes]],
    language: str | None, model_opt: dict, settings,
) -> dict:
    """Transcribe each window concurrently (bounded), then merge text + offset
    every segment onto the global timeline so timestamps stay continuous."""
    sem = asyncio.Semaphore(max(1, getattr(settings, "transcription_chunk_concurrency", 3)))
    retries = max(0, getattr(settings, "transcription_window_retries", 1))
    backoff = getattr(settings, "transcription_window_retry_backoff_s", 0.5)

    async def _one(offset_audio):
        offset, wav_bytes = offset_audio
        async with sem:
            for attempt in range(retries + 1):
                try:
                    res = await _transcribe_one_vllm(
                        url, model_id, wav_bytes, language, model_opt, settings
                    )
                    return offset, res
                except BackendNotConfigured:
                    # Retry transient window failures so one blip on 1 of N windows
                    # doesn't fail the whole request (and trigger the client's far more
                    # expensive whole-meeting retry). Re-raise after the last attempt.
                    if attempt >= retries:
                        raise
                    if backoff:
                        await asyncio.sleep(backoff * (attempt + 1))

    # return_exceptions so a sibling failure doesn't cancel in-flight windows mid-
    # inference; then fail all-or-nothing (a clean 503, never a partial transcript).
    results = await asyncio.gather(*(_one(w) for w in windows), return_exceptions=True)
    failed = next((r for r in results if isinstance(r, BaseException)), None)
    if failed is not None:
        raise failed
    parts = results  # list of (offset, res), order preserved by gather
    texts, segments = [], []
    for offset, res in parts:
        if res["text"]:
            texts.append(res["text"])
        for s in res.get("segments", []):
            segments.append({"start": s["start"] + offset, "end": s["end"] + offset, "text": s["text"]})
    merged = {
        "text": " ".join(texts),
        "model": model_opt["name"],
        "language": language or "auto",
        "stub": False,
    }
    if segments:
        merged["segments"] = segments
    return merged


async def _transcribe_vllm(audio: bytes, model_opt: dict, language: str | None, settings) -> dict:
    """Proxy to a vLLM server's OpenAI-compatible /v1/audio/transcriptions.

    The option's `model_id` selects the served model. The endpoint defaults to the
    shared `SPEECH_VLLM_ENDPOINT` but an option may override it (its own `endpoint`)
    so a second model — e.g. qwen3-asr — can live on a separate vLLM process/port.

    Audio over `transcription_chunk_bytes` is split into windows and transcribed
    concurrently (vLLM rejects >~25 MB outright), keeping each request small + fast.
    """
    endpoint = model_opt.get("endpoint") or settings.vllm_endpoint
    if not endpoint:
        raise BackendNotConfigured(
            "vllm endpoint not configured (set SPEECH_VLLM_ENDPOINT or the option's endpoint)"
        )
    model_id = model_opt.get("model_id")
    if not model_id:
        raise BackendNotConfigured(
            f"vllm transcription option '{model_opt.get('name')}' is missing model_id"
        )
    url = f"{endpoint.rstrip('/')}/v1/audio/transcriptions"

    chunk_bytes = getattr(settings, "transcription_chunk_bytes", 0)
    if chunk_bytes and len(audio) > chunk_bytes:
        windows = _split_wav_windows(audio, getattr(settings, "transcription_window_s", 540.0))
        if windows and len(windows) > 1:
            return await _transcribe_windows_vllm(
                url, model_id, windows, language, model_opt, settings
            )
    return await _transcribe_one_vllm(url, model_id, audio, language, model_opt, settings)


def _load_whisperx_transcriber(model_id: str, settings):
    """Load a WhisperX (faster-whisper) transcriber. Lazily imported so the
    service runs without whisperx/torch installed; returns a run(path, language)
    callable that encapsulates all whisperx usage (mock this seam in tests)."""
    try:
        import whisperx
    except ImportError as exc:
        raise BackendNotConfigured(
            "whisperx is not installed on this host (real transcription unavailable)"
        ) from exc
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = whisperx.load_model(model_id, device, compute_type=compute_type)

    def _run(path: str, language: str | None) -> dict:
        audio_arr = whisperx.load_audio(path)
        kwargs = {"language": language} if language and language != "auto" else {}
        return model.transcribe(audio_arr, **kwargs)

    return _run


async def _transcribe_whisperx(
    audio: bytes, model_opt: dict, language: str | None, settings
) -> dict:
    """Transcribe a file with a local WhisperX model (e.g. a fine-tuned CT2 build)."""
    model_id = model_opt.get("model_id")
    if not model_id:
        raise BackendNotConfigured(
            f"whisperx transcription option '{model_opt.get('name')}' is missing model_id"
        )

    def _blocking() -> dict:
        transcriber = _load_whisperx_transcriber(model_id, settings)
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(audio)
            tmp.flush()
            return transcriber(tmp.name, language)

    try:
        result = await asyncio.to_thread(_blocking)
    except BackendNotConfigured:
        raise
    except Exception as exc:  # model load / decode failure → upstream 503
        raise BackendNotConfigured(f"whisperx transcription backend unavailable: {exc}") from exc
    segments = [
        {"start": float(s["start"]), "end": float(s["end"]), "text": s.get("text", "").strip()}
        for s in result.get("segments", [])
    ]
    return {
        "text": " ".join(s["text"] for s in segments).strip(),
        "model": model_opt["name"],
        "language": result.get("language", language or "auto"),
        "segments": segments,
        "stub": False,
    }


async def transcribe(audio: bytes, model_opt: dict, language: str | None, settings) -> dict:
    if _stub_enabled(settings, model_opt):
        ref = model_opt.get("model_id") or model_opt["name"]
        return {
            "text": f"[stub transcription — {len(audio)} bytes via {ref}]",
            "model": model_opt["name"],
            "language": language or "auto",
            # Timestamps aligned to the stub diarization turns so the merge path works.
            "segments": [
                {"start": 0.0, "end": 2.4, "text": "[stub] kumusta kayong lahat"},
                {"start": 2.6, "end": 4.8, "text": "[stub] mabuti naman, salamat"},
            ],
            "stub": True,
        }
    backend = model_opt.get("backend")
    if backend == "vllm":
        return await _transcribe_vllm(audio, model_opt, language, settings)
    if backend == "whisperx":
        return await _transcribe_whisperx(audio, model_opt, language, settings)
    if backend == "whisperlive":
        raise BackendNotConfigured(
            "whisperlive is a realtime backend — use the WS /v1/realtime endpoint, "
            "not file transcription"
        )
    raise BackendNotConfigured(f"unknown transcription backend '{backend}'")


# --- diarization --------------------------------------------------------------


# Diarization runs one pyannote Pipeline on a single GPU whose (unified) memory is
# shared with the vLLMs. Run every diarization job on a DEDICATED single-worker
# executor: that serializes load+inference (one stateful pipeline, one CUDA context,
# no cold-cache double-load) AND keeps the potentially slow first-call model load off
# the shared default thread pool that whisperx/kokoro use (no cross-capability
# starvation). lru_cache(maxsize=1) then keeps just the active model resident.
_DIAR_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="diarize")


@lru_cache(maxsize=1)
def _load_pyannote_pipeline(model_id: str, token: str):
    """Load a pyannote diarization pipeline, **cached** so the model is read from
    disk and moved to the GPU once, not on every request. maxsize=1 keeps only the
    active model resident (a switch evicts the prior one) — important on a GPU host's
    shared unified memory. Only ever invoked on the single-worker `_DIAR_EXECUTOR`.

    Imported lazily so the service runs (in stub mode) on hosts without
    pyannote.audio / torch installed. Runs on CUDA when available (the research
    verdict: GPU is ~100x faster than the Grace CPU on this box), else CPU.
    """
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise BackendNotConfigured(
            "pyannote.audio is not installed on this host (real diarization unavailable)"
        ) from exc
    try:
        pipeline = Pipeline.from_pretrained(model_id, token=token)  # pyannote 4.x
    except TypeError:
        pipeline = Pipeline.from_pretrained(model_id, use_auth_token=token)  # 3.x
    if pipeline is None:
        # from_pretrained returns None on a bad/ungated token instead of raising.
        raise BackendNotConfigured(
            "pyannote pipeline failed to load (check the HF token and model gating)"
        )
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    return pipeline


def clear_diarization_pipeline_cache() -> None:
    """Release the cached pyannote pipeline (e.g. after switching the active model
    via /admin/models/diarization) so the old model's VRAM is freed."""
    _load_pyannote_pipeline.cache_clear()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


async def _diarize_pyannote(
    audio: bytes,
    model_opt: dict,
    num_speakers: int | None,
    settings,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> dict:
    """Run pyannote speaker diarization on the audio and return speaker-labeled turns.

    `num_speakers` pins the count; `min_speakers`/`max_speakers` instead bound the
    auto-detected count (use these when the exact number is unknown). pyannote
    accepts all three as pipeline kwargs.
    """
    if not settings.pyannote_hf_token:
        raise BackendNotConfigured(
            "pyannote diarization requires SPEECH_PYANNOTE_HF_TOKEN (the model is gated on HF)"
        )

    def _blocking():
        pipeline = _load_pyannote_pipeline(model_opt["model_id"], settings.pyannote_hf_token)
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(audio)
            tmp.flush()
            kwargs = {}
            if num_speakers:
                kwargs["num_speakers"] = num_speakers
            if min_speakers:
                kwargs["min_speakers"] = min_speakers
            if max_speakers:
                kwargs["max_speakers"] = max_speakers
            return pipeline(tmp.name, **kwargs)

    try:
        # Dedicated single-worker executor → serial load+inference, off the shared pool.
        result = await asyncio.get_running_loop().run_in_executor(_DIAR_EXECUTOR, _blocking)
    except BackendNotConfigured:
        raise
    except Exception as exc:  # load/run failure (OOM, bad audio) → upstream 503
        raise BackendNotConfigured(f"pyannote diarization backend unavailable: {exc}") from exc
    # pyannote 4.x returns a DiarizeOutput(speaker_diarization=Annotation, ...);
    # 3.x returned the Annotation directly. Support both.
    annotation = getattr(result, "speaker_diarization", result)
    segments = [
        {"speaker": speaker, "start": float(turn.start), "end": float(turn.end), "text": None}
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    return {
        "segments": segments,
        "num_speakers": num_speakers or len({s["speaker"] for s in segments}),
        "model": model_opt["name"],
        "stub": False,
    }


async def diarize(
    audio: bytes,
    model_opt: dict,
    num_speakers: int | None,
    settings,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> dict:
    if _stub_enabled(settings, model_opt):
        return {
            "segments": [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.5, "text": None},
                {"speaker": "SPEAKER_01", "start": 2.5, "end": 5.0, "text": None},
            ],
            "num_speakers": num_speakers or 2,
            "model": model_opt["name"],
            "stub": True,
        }
    backend = model_opt.get("backend")
    if backend == "pyannote":
        return await _diarize_pyannote(
            audio, model_opt, num_speakers, settings, min_speakers, max_speakers
        )
    # nemo / Sortformer is a *streaming* engine — used on WS /v1/realtime, not batch diarize.
    raise BackendNotConfigured(
        f"diarization backend '{backend}' is not a batch backend (use WS /v1/realtime for streaming)"
    )


# --- recorded-meeting flow ----------------------------------------------------


async def process_recorded_meeting(
    audio: bytes, registry, settings, num_speakers: int | None = None, style: str = "minutes"
) -> dict:
    """Recorded-meeting flow: transcribe + diarize → "who said what" → summary.

    Uses the active model for each capability. When STT returns timestamped
    segments they are merged with diarization turns; otherwise we fall back to the
    diarization turns (speakers + times) alongside the full transcript text.
    """
    tx = await transcribe(audio, registry.active("transcription"), None, settings)
    dz = await diarize(audio, registry.active("diarization"), num_speakers, settings)

    tx_segments = tx.get("segments")
    if tx_segments:
        # fill_nearest: the user-facing meeting transcript shouldn't show null
        # speakers for words that fall just outside a diarization turn.
        segments = merge_transcript_with_diarization(
            tx_segments, dz["segments"], fill_nearest=True
        )
    else:
        segments = dz["segments"]

    summary = await summarize(tx["text"], style, registry.active("summarization"), settings)

    return {
        "text": tx["text"],
        "segments": segments,
        "num_speakers": dz["num_speakers"],
        "summary": summary["summary"],
        "style": style,
        "stub": bool(tx.get("stub") or dz.get("stub") or summary.get("stub")),
        "models": {
            "transcription": tx["model"],
            "diarization": dz["model"],
            "summarization": summary["model"],
        },
    }


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _gap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Non-negative time gap between two intervals (0 if they touch or overlap)."""
    return max(0.0, b_start - a_end, a_start - b_end)


def merge_transcript_with_diarization(
    transcript_segments: list[dict], diar_segments: list[dict], fill_nearest: bool = False
) -> list[dict]:
    """Combine STT segments with diarization turns → "who said what".

    Each transcript segment (`{"start", "end", "text"}`) is labeled with the
    diarization speaker (`{"speaker", "start", "end"}`) whose turn it overlaps most
    in time. Returns `[{"speaker", "start", "end", "text"}]`. Pure function.

    When a segment overlaps no turn, `speaker` is None — unless `fill_nearest=True`,
    in which case it is attributed to the temporally nearest turn (so brief gaps,
    e.g. a word just past a turn boundary, don't surface as null speakers). With no
    turns at all, `speaker` stays None (never fabricate a speaker).
    """
    merged = []
    for seg in transcript_segments:
        best_speaker, best_overlap = None, 0.0
        for turn in diar_segments:
            ov = _overlap(seg["start"], seg["end"], turn["start"], turn["end"])
            if ov > best_overlap:
                best_speaker, best_overlap = turn["speaker"], ov
        if best_speaker is None and fill_nearest and diar_segments:
            nearest = min(
                diar_segments,
                key=lambda t: _gap(seg["start"], seg["end"], t["start"], t["end"]),
            )
            best_speaker = nearest["speaker"]
        merged.append(
            {
                "speaker": best_speaker,
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"],
            }
        )
    return merged


# --- summarization ------------------------------------------------------------


_SUMMARY_INSTRUCTIONS = {
    "minutes": "Write concise meeting minutes (key decisions and discussion points) from the transcript below.",
    "summary": "Write a concise summary of the transcript below.",
    "actions": "Extract a bulleted list of action items (owner and task) from the transcript below.",
}


async def _vllm_chat(messages: list[dict], model_opt: dict, settings) -> str:
    """Call a vLLM-hosted instruct LLM via OpenAI-compatible /v1/chat/completions."""
    endpoint = model_opt.get("endpoint") or settings.vllm_endpoint
    if not endpoint:
        raise BackendNotConfigured(
            "vllm endpoint not configured (set SPEECH_VLLM_ENDPOINT or the option's endpoint)"
        )
    model_id = model_opt.get("model_id")
    if not model_id:
        raise BackendNotConfigured(f"vllm option '{model_opt.get('name')}' is missing model_id")
    url = f"{endpoint.rstrip('/')}/v1/chat/completions"
    try:
        resp = await _post(
            url, json={"model": model_id, "messages": messages}, timeout=_VLLM_TIMEOUT
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise BackendNotConfigured(f"vllm chat backend unavailable: {exc}") from exc
    try:
        return resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise BackendNotConfigured(
            f"vllm chat returned an unexpected response shape: {exc}"
        ) from exc


async def _summarize_vllm(text: str, style: str, model_opt: dict, settings) -> dict:
    """Summarize a transcript with a vLLM-hosted instruct LLM via /v1/chat/completions."""
    instruction = _SUMMARY_INSTRUCTIONS.get(style, _SUMMARY_INSTRUCTIONS["summary"])
    messages = [
        {"role": "system", "content": f"You are a meeting assistant. {instruction}"},
        {"role": "user", "content": text},
    ]
    return {
        "summary": await _vllm_chat(messages, model_opt, settings),
        "model": model_opt["name"],
        "stub": False,
    }


async def summarize(text: str, style: str, model_opt: dict, settings) -> dict:
    if _stub_enabled(settings, model_opt):
        ref = model_opt.get("model_id") or model_opt["name"]
        return {
            "summary": f"[stub {style} of {len(text)} chars via {ref}]",
            "model": model_opt["name"],
            "stub": True,
        }
    backend = model_opt.get("backend")
    if backend == "vllm":
        return await _summarize_vllm(text, style, model_opt, settings)
    raise BackendNotConfigured(f"summarization backend '{backend}' not yet wired")


# --- conversation -------------------------------------------------------------


_CONVERSATION_SYSTEM = "You are a helpful voice assistant. Reply concisely and conversationally."


async def converse(audio: bytes, registry, settings, system: str | None = None) -> dict:
    """One 1:1 voice-conversation turn: transcribe the user's audio, get an LLM
    reply, and synthesize a spoken reply. This is the STT->LLM->TTS engine a
    Pipecat/LiveKit loop drives (orchestration itself is client-side).

    Returns `user_text`, the LLM `reply` text, and a best-effort `reply_audio`
    (base64) + `reply_audio_format`. `reply_audio` is None only when no TTS backend
    is available. `stub` flags whether the transcript/reply are stubbed;
    `reply_audio_stub` separately flags whether the audio is stub (silent).
    """
    tx = await transcribe(audio, registry.active("transcription"), None, settings)
    user_text = tx["text"]
    llm = registry.active("summarization")  # the shared GPU host instruct LLM

    if _stub_enabled(settings, llm):
        reply = f"[stub reply to: {user_text}]"
        reply_stub = True
    else:
        messages = [
            {"role": "system", "content": system or _CONVERSATION_SYSTEM},
            {"role": "user", "content": user_text},
        ]
        reply = await _vllm_chat(messages, llm, settings)
        reply_stub = False

    reply_audio, reply_audio_format, reply_audio_stub = await _synthesize_reply_audio(
        reply, registry, settings
    )

    return {
        "user_text": user_text,
        "reply": reply,
        "reply_audio": reply_audio,            # base64 audio, or None if no TTS backend available
        "reply_audio_format": reply_audio_format,
        "reply_audio_stub": reply_audio_stub,  # True when the audio is flagged stub (silence)
        "stub": bool(tx.get("stub") or reply_stub),
        "models": {"transcription": tx["model"], "llm": llm["name"]},
    }


async def _synthesize_reply_audio(reply: str, registry, settings):
    """Best-effort TTS of the assistant reply. Returns (base64_audio, format, stub),
    or (None, None, None) if no TTS backend is available — the text reply still stands."""
    try:
        tts = await synthesize(reply, registry.active("tts"), settings)
    except BackendNotConfigured:
        return None, None, None
    audio = tts.get("audio")
    if not audio:
        return None, None, None
    return base64.b64encode(audio).decode(), tts.get("format"), tts.get("stub", False)


# --- TTS (/v1/audio/speech) ---------------------------------------------------


def _stub_wav_bytes(seconds: int = 1, rate: int = 16000) -> bytes:
    """A short silent WAV so the speech contract works without a TTS engine."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<" + "h" * (rate * seconds), *([0] * rate * seconds)))
    return buf.getvalue()


_TTS_FORMAT_BY_CONTENT_TYPE = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/opus": "opus",
    "audio/ogg": "opus",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/l16": "pcm",
    "audio/pcm": "pcm",
}


def _format_from_content_type(content_type: str | None, fallback: str) -> str:
    ct = (content_type or "").split(";")[0].strip().lower()
    return _TTS_FORMAT_BY_CONTENT_TYPE.get(ct, fallback)


async def _synthesize_vllm(
    text, model_opt, settings, voice, response_format, expression, reference_audio, speed
) -> dict:
    """Proxy to a vLLM-served TTS model (e.g. Orpheus) via OpenAI-compatible /v1/audio/speech."""
    endpoint = model_opt.get("endpoint") or settings.tts_endpoint
    if not endpoint:
        raise BackendNotConfigured(
            "tts endpoint not configured (set SPEECH_TTS_ENDPOINT or the option's endpoint)"
        )
    model_id = model_opt.get("model_id")
    if not model_id:
        raise BackendNotConfigured(f"tts option '{model_opt.get('name')}' is missing model_id")
    payload = {
        "model": model_id,
        "input": text,
        "voice": voice or "default",
        "response_format": response_format,
        "speed": speed,
    }
    if expression:
        payload["expression"] = expression
    if reference_audio:
        payload["reference_audio"] = reference_audio  # base64 clip for voice cloning
    url = f"{endpoint.rstrip('/')}/v1/audio/speech"
    try:
        resp = await _post(url, json=payload, timeout=_VLLM_TIMEOUT)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise BackendNotConfigured(f"tts backend unavailable: {exc}") from exc
    # Trust the backend's actual Content-Type so the response header can't mislabel
    # the bytes (e.g. backend ignored response_format).
    fmt = _format_from_content_type(resp.headers.get("content-type"), response_format)
    return {
        "audio": resp.content,
        "format": fmt,
        "model": model_opt["name"],
        "voice": voice,
        "stub": False,
    }


def _load_kokoro_synth(model_opt: dict, settings):
    """Load Kokoro (local TTS). Lazily imported so the service runs without it;
    returns a synth(text, voice) -> wav-bytes callable (mock this seam in tests)."""
    try:
        from kokoro import KPipeline
        import numpy as np
    except ImportError as exc:
        raise BackendNotConfigured(
            "kokoro is not installed on this host (real TTS unavailable)"
        ) from exc

    lang_code = model_opt.get("lang") or "a"  # 'a' = American English (Kokoro default)
    default_voice = model_opt.get("voice") or "af_heart"
    pipeline = KPipeline(lang_code=lang_code)

    def _synth(text: str, voice: str | None) -> bytes:
        chunks = [audio for _, _, audio in pipeline(text, voice=voice or default_voice)]
        samples = np.concatenate(chunks) if chunks else np.zeros(1, dtype="float32")
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)  # Kokoro outputs 24 kHz
            w.writeframes(pcm)
        return buf.getvalue()

    return _synth


async def _synthesize_kokoro(text, model_opt, settings, voice) -> dict:
    """Kokoro local TTS via a lazily-loaded, mock-injectable engine (offloaded to a thread)."""

    def _blocking() -> bytes:
        synth = _load_kokoro_synth(model_opt, settings)
        return synth(text, voice)

    try:
        audio = await asyncio.to_thread(_blocking)
    except BackendNotConfigured:
        raise
    except Exception as exc:  # synthesis failure → 503, never fabricated audio
        raise BackendNotConfigured(f"kokoro tts backend unavailable: {exc}") from exc
    return {
        "audio": audio,
        "format": "wav",
        "model": model_opt["name"],
        "voice": voice,
        "stub": False,
    }


async def synthesize(
    text: str,
    model_opt: dict,
    settings,
    voice: str | None = None,
    response_format: str = "wav",
    expression: str | None = None,
    reference_audio: str | None = None,
    speed: float = 1.0,
) -> dict:
    """Text-to-speech. Returns {audio: bytes, format, model, voice, stub}."""
    if _stub_enabled(settings, model_opt):
        return {
            "audio": _stub_wav_bytes(),
            "format": "wav",
            "model": model_opt["name"],
            "voice": voice,
            "stub": True,
        }
    backend = model_opt.get("backend")
    if backend == "vllm":
        return await _synthesize_vllm(
            text, model_opt, settings, voice, response_format, expression, reference_audio, speed
        )
    if backend == "kokoro":
        return await _synthesize_kokoro(text, model_opt, settings, voice)
    raise BackendNotConfigured(f"tts backend '{backend}' not yet wired")
