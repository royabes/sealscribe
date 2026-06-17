"""Real-time STT backends for WS /v1/realtime.

A backend is an async context manager exposing:
  - ``stub``: bool
  - ``async feed(audio: bytes) -> list[dict]``   partial frames available now
  - ``async finish() -> dict``                    the final frame

The gateway router stays backend-agnostic: stub mode runs without a GPU, while
WhisperLiveBackend proxies to a real WhisperLive WebSocket server.
"""

import asyncio
import json

from app.speaker_bank import SpeakerBank


class RealtimeConfigError(Exception):
    """A realtime backend is selected but not configured (e.g. no endpoint)."""


# WhisperLive handshake options (other than model/language) we let models.yaml tune — chiefly to
# suppress Whisper's silence-hallucination (phantom 'Bye.'/'Hi.' on quiet gaps) in live captions.
_WHISPERLIVE_TUNING = (
    "no_speech_thresh", "clip_audio", "vad_parameters", "same_output_threshold",
    "send_last_n_segments", "initial_prompt",
)


class StubRealtimeBackend:
    stub = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def feed(self, audio: bytes) -> list[dict]:
        return [{"text": f"[stub partial: {len(audio)} bytes]", "stub": True}]

    async def finish(self) -> dict:
        return {"text": "[stub final]", "stub": True}


def _frame_from_whisperlive(raw) -> dict | None:
    """Translate a WhisperLive message into a {text, stub} frame (or None)."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    segments = data.get("segments")
    if not segments:
        return None
    text = " ".join(s.get("text", "") for s in segments).strip()
    return {"text": text, "stub": False}


class WhisperLiveBackend:
    """Proxy to a WhisperLive WebSocket server (faster-whisper streaming STT).

    NOTE: WhisperLive's exact wire protocol (config fields, end-of-audio signal,
    segment message shape) must be validated against a live server — this is the
    documented shape and is exercised only by the opt-in integration test. The
    per-chunk drain model (push audio, relay whatever segments are ready) trades
    some latency for a simple, stable proxy; tune on the real backend.
    """

    stub = False
    _PARTIAL_DRAIN_S = 0.1
    _FINAL_WAIT_S = 3.0

    def __init__(self, endpoint: str, model_id: str | None, language: str | None = None,
                 config: dict | None = None):
        self._url = endpoint
        self._model_id = model_id
        self._language = language
        self._config = config or {}   # extra WhisperLive handshake options (VAD / no-speech tuning)
        self._ws = None

    def _handshake_payload(self) -> dict:
        """The WhisperLive config sent on connect. The base fields plus any tuning options
        (no_speech_thresh / clip_audio / vad_parameters / same_output_threshold) that suppress
        silence-hallucination — these come from the active model's config in models.yaml."""
        payload = {
            "uid": "speech-service",
            "language": self._language,
            "task": "transcribe",
            "model": self._model_id,
            "use_vad": True,
        }
        payload.update(self._config)
        return payload

    async def __aenter__(self):
        import websockets

        self._ws = await websockets.connect(self._url)
        await self._ws.send(json.dumps(self._handshake_payload()))
        return self

    async def __aexit__(self, *exc):
        if self._ws is not None:
            await self._ws.close()
        return False

    async def feed(self, audio: bytes) -> list[dict]:
        await self._ws.send(audio)
        return await self._drain(self._PARTIAL_DRAIN_S)

    async def finish(self) -> dict:
        # WhisperLive emits segments as audio streams and treats ANY non-audio (text)
        # frame as audio — a JSON end-marker crashes it ("bytes-like object required,
        # not 'str'", validated against WhisperLive 0.9.0). So just drain the remaining
        # segments rather than sending an end signal.
        frames = await self._drain(self._FINAL_WAIT_S)
        return frames[-1] if frames else {"text": "", "stub": False}

    async def _drain(self, timeout: float) -> list[dict]:
        """Collect transcription frames the server has emitted, up to ``timeout``."""
        frames = []
        while True:
            try:
                raw = await asyncio.wait_for(self._ws.recv(), timeout=timeout)
            except Exception:  # timeout or connection closed → stop draining
                break
            frame = _frame_from_whisperlive(raw)
            if frame is not None:
                frames.append(frame)
        return frames


def make_realtime_backend(model_opt: dict, settings):
    """Select a realtime backend for the active model. Raises RealtimeConfigError
    when a real backend is chosen but not configured."""
    if settings.dev_stub_mode or model_opt.get("backend") == "stub":
        return StubRealtimeBackend()
    backend = model_opt.get("backend")
    if backend == "whisperlive":
        if not settings.whisperlive_endpoint:
            raise RealtimeConfigError(
                "whisperlive realtime backend requires SPEECH_WHISPERLIVE_ENDPOINT"
            )
        # forward only the tunable WhisperLive options from the model config (not metadata keys)
        tune = {k: model_opt[k] for k in _WHISPERLIVE_TUNING if k in model_opt}
        return WhisperLiveBackend(settings.whisperlive_endpoint, model_opt.get("model_id"),
                                  config=tune)
    # qwen3-asr-realtime via vLLM /v1/realtime is wired later (M3/M4).
    raise RealtimeConfigError(f"realtime backend '{backend}' not yet wired (milestone M3/M4)")


# --- live speaker labels ------------------------------------------------------
#
# A live diarizer exposes ``stub`` and ``async speaker_for(audio) -> str | None``.
# The realtime router attaches the returned label to each transcription frame.
# Live diarization is optional: captions stream with or without it.

_STREAMING_DIAR_BACKENDS = {"centroid", "diart", "nemo"}

# The realtime WS wire format is 16 kHz mono float32 PCM (what WhisperLive and the browser
# already exchange). The streaming diarizer consumes the SAME bytes, so it parses float32 by
# default; set sample_format: s16 for an int16 source.
_DEFAULT_SAMPLE_FORMAT = "f32"
_BYTES_PER_SAMPLE = {"f32": 4, "s16": 2}


class StubLiveDiarizer:
    """Flagged stub speaker labels that alternate across chunks (no GPU)."""

    stub = True

    def __init__(self):
        self._n = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def speaker_for(self, audio: bytes) -> str:
        speaker = f"SPEAKER_{self._n % 2:02d}"
        self._n += 1
        return speaker


class _DiartStreamingDiarizer:
    """Best-effort diart streaming speaker labels.

    Maintains a rolling 16 kHz mono buffer and runs diart's incremental pipeline,
    returning the most recent speaker. NOTE: diart's exact streaming call and the
    inbound audio framing must be validated on the GPU host; `speaker_for` returns
    None on any error so live captions keep streaming without labels rather than
    crashing the connection."""

    _SAMPLE_RATE = 16000

    def __init__(self, model_opt: dict, settings):
        try:
            import numpy as np
            from diart import SpeakerDiarization, SpeakerDiarizationConfig
            from pyannote.core import SlidingWindow, SlidingWindowFeature
        except ImportError as exc:
            raise RealtimeConfigError(
                "diart is not installed (real-time diarization unavailable)"
            ) from exc
        self._np = np
        self._SlidingWindow = SlidingWindow
        self._SlidingWindowFeature = SlidingWindowFeature
        config = SpeakerDiarizationConfig()
        self._pipeline = SpeakerDiarization(config)
        self._duration = float(getattr(config, "duration", 5.0))
        self._buffer = np.zeros(0, dtype="float32")

    def speaker_for(self, audio: bytes):
        try:
            chunk = self._np.frombuffer(audio, dtype="<i2").astype("float32") / 32768.0
            self._buffer = self._np.concatenate([self._buffer, chunk])
            need = int(self._duration * self._SAMPLE_RATE)
            if self._buffer.shape[0] < need:
                return None  # not enough audio for a diart block yet
            window = self._buffer[-need:]
            step = 1.0 / self._SAMPLE_RATE
            feature = self._SlidingWindowFeature(
                window.reshape(-1, 1),
                self._SlidingWindow(start=0.0, duration=step, step=step),
            )
            prediction = self._pipeline([feature])[0]
            labels = list(prediction.itertracks(yield_label=True))
            return labels[-1][2] if labels else None
        except Exception:
            return None  # degrade gracefully — stream captions without a label


def _load_embedder(model_opt: dict, settings):
    """A callable: 16 kHz mono PCM-16 bytes → a speaker-embedding vector (list[float]).

    Reuses the speaker-embedding model BUNDLED IN the already-deployed (and HF-accepted)
    diarization pipeline (community-1) — so no extra gated model is needed. Best-effort:
    raises RealtimeConfigError if unavailable so the caller degrades to caption-only."""
    try:
        import numpy as np
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RealtimeConfigError(
            "pyannote/torch not installed (centroid diarization unavailable)"
        ) from exc
    token = getattr(settings, "pyannote_hf_token", None)
    pipeline = Pipeline.from_pretrained(
        model_opt.get("diar_pipeline", "pyannote/speaker-diarization-community-1"), token=token
    )
    # the callable embedding model bundled in the pipeline (`embedding` is its config dict)
    embedding = getattr(pipeline, "_embedding", None)
    if embedding is None or not callable(embedding):
        raise RealtimeConfigError("diarization pipeline exposes no callable speaker embedding")
    fmt = model_opt.get("sample_format", _DEFAULT_SAMPLE_FORMAT)

    def embed(audio: bytes):
        if fmt == "s16":
            wav = np.frombuffer(audio, dtype="<i2").astype("float32") / 32768.0
        else:  # the live WS wire format: 16 kHz mono float32 (already in [-1, 1])
            wav = np.frombuffer(audio, dtype="<f4").astype("float32")
        if wav.size == 0:
            return None
        waveforms = torch.from_numpy(wav).reshape(1, 1, -1)   # (batch=1, channel=1, samples)
        out = np.asarray(embedding(waveforms))                # (1, dim)
        vec = out[0]
        if not np.all(np.isfinite(vec)):
            return None
        return [float(x) for x in vec]

    return embed


class _CentroidStreamingDiarizer:
    """STABLE streaming speaker labels: a rolling buffer + a per-session SpeakerBank fed by a
    speaker-embedding model. Each ~window_s of audio yields an embedding that the bank matches
    to a known speaker (or spawns one), so the SAME voice keeps the SAME id all meeting — the
    fix for per-window label drift. Degrades to the last stable label (never crashes the WS)."""

    _SAMPLE_RATE = 16000

    def __init__(self, model_opt: dict, settings, embedder=None):
        self._bank = SpeakerBank(threshold=float(model_opt.get("threshold", 0.75)),
                                 max_speakers=int(model_opt.get("max_speakers", 20)))
        self._window_s = float(model_opt.get("window_s", 2.0))
        fmt = model_opt.get("sample_format", _DEFAULT_SAMPLE_FORMAT)
        self._bytes_per_sample = _BYTES_PER_SAMPLE.get(fmt, 4)
        self._embed = embedder or _load_embedder(model_opt, settings)
        self._buf = bytearray()
        self._last = None

    def speaker_for(self, audio: bytes):
        try:
            self._buf.extend(audio)
            need = max(self._bytes_per_sample,
                       int(self._window_s * self._SAMPLE_RATE) * self._bytes_per_sample)
            if len(self._buf) < need:
                return self._last
            emb = self._embed(bytes(self._buf[-need:]))
            if emb is not None:
                self._last = self._bank.assign(emb)
            # keep the buffer bounded (a few windows of context)
            if len(self._buf) > need * 4:
                self._buf = bytearray(self._buf[-need * 2:])
            return self._last
        except Exception:
            return self._last   # degrade: keep the last stable label, never break the stream


def _load_streaming_diarizer(model_opt: dict, settings):
    """Load a streaming diarization engine (diart / NeMo Sortformer).

    diart is implemented (best-effort, validate-on-box). NeMo Sortformer streaming
    is a larger lift left for the GPU host. Anything unavailable raises so no fake
    labels are emitted (real mode then streams captions without speaker labels)."""
    backend = model_opt.get("backend")
    if backend == "centroid":
        return _CentroidStreamingDiarizer(model_opt, settings)
    if backend == "diart":
        return _DiartStreamingDiarizer(model_opt, settings)
    if backend == "nemo":
        try:
            import nemo  # noqa: F401
        except ImportError as exc:
            raise RealtimeConfigError(
                "NeMo is not installed (Sortformer diarization unavailable)"
            ) from exc
        raise RealtimeConfigError(
            "Sortformer streaming diarizer not yet implemented on this host (validate on box)"
        )
    raise RealtimeConfigError(f"unknown streaming diarization backend '{backend}'")


class StreamingDiarizer:
    """Adapter over a streaming diarization engine loaded via _load_streaming_diarizer."""

    stub = False

    def __init__(self, model_opt: dict, settings):
        self._model_opt = model_opt
        self._settings = settings
        self._impl = None

    async def __aenter__(self):
        self._impl = _load_streaming_diarizer(self._model_opt, self._settings)
        return self

    async def __aexit__(self, *exc):
        return False

    async def speaker_for(self, audio: bytes):
        # Offload the (CPU-heavy) inference so it doesn't block the event loop.
        return await asyncio.to_thread(self._impl.speaker_for, audio)


def make_live_diarizer(model_opt: dict, settings):
    """Select a live diarizer, or None when live speaker labels are not enabled.

    Real-time labels are turned on by making a *streaming* diarization model
    (diart / Sortformer) active; a batch model (pyannote) means captions-only
    (do high-accuracy diarization in a post-pass via /v1/diarize)."""
    if settings.dev_stub_mode or model_opt.get("backend") == "stub":
        return StubLiveDiarizer()
    if model_opt.get("backend") in _STREAMING_DIAR_BACKENDS:
        return StreamingDiarizer(model_opt, settings)
    return None
