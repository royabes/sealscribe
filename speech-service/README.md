# speech-service

A self-hosted, **OpenAI-compatible** speech gateway: speech-to-text, speaker **diarization**
(batch *and* stable streaming), local-LLM **summarization**, and **text-to-speech** — behind one
stable API, with a config-driven model registry, an honest stub mode, and fail-closed `503`s.

Part of [**Sealscribe**](../README.md). It wraps off-the-shelf engines (Whisper, pyannote, Kokoro, your
local LLM) — the value is unifying them behind a single OpenAI-compatible contract.

## Endpoints

| Endpoint | Capability |
|---|---|
| `POST /v1/audio/transcriptions` | STT (Whisper) — OpenAI-compatible |
| `POST /v1/diarize` | batch speaker diarization (pyannote) |
| `WS /v1/realtime` | live streaming STT **with stable per-voice speaker labels** |
| `POST /v1/summarize` | summarization / minutes via a local LLM |
| `POST /v1/audio/speech` | TTS (Kokoro) — OpenAI-compatible |
| `GET /healthz` · `GET /readyz` | liveness · readiness (per-capability `configured` flags) |
| `PATCH /admin/models/{capability}` | hot-swap the active model for a capability |

## Quick start (stub mode — no GPU, no models)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
SPEECH_DEV_STUB_MODE=true uvicorn app.main:app --port 8080
# every capability returns flagged data: {"stub": true, ...}
curl -F file=@sample.wav http://localhost:8080/v1/audio/transcriptions
```

`requirements.txt` is deliberately light; the ML engines are lazy-imported and only needed for
real mode.

## Real mode

Capabilities are driven by [`config/models.yaml`](config/models.yaml) — each has an `active` model
and `options`. Backends are reached over HTTP (set their endpoints in the environment) or via
local libs:

```bash
export SPEECH_DEV_STUB_MODE=false
export SPEECH_VLLM_ENDPOINT=http://localhost:8001        # a Whisper/ASR server (OpenAI-style)
export SPEECH_WHISPERLIVE_ENDPOINT=ws://localhost:9090   # WhisperLive, for /v1/realtime
# summarization routes to any OpenAI-compatible LLM endpoint set in models.yaml
uvicorn app.main:app --port 8080
```

Optional local backends (install only what you need): `pip install "pyannote.audio>=3.1" torch
torchaudio` (diarization), `pip install kokoro soundfile numpy` (TTS). Anything unconfigured
returns an honest `503` rather than a fake result. A `Dockerfile` + `docker-compose.yml` are
included, plus per-backend Dockerfiles under [`docker/`](docker/).

## Config & auth

All settings are environment variables prefixed `SPEECH_` (see [`.env.example`](.env.example)).
Set `SPEECH_REQUIRE_AUTH=true` and `SPEECH_API_KEYS=...` to require a bearer key. The stable
streaming diarizer pairs a per-session **SpeakerBank** (running-average voice centroids) with a
pyannote embedding, so the same voice keeps one ID across a session.

## Tests

```bash
pytest -q     # 115 passing in stub mode — GPU-free, runs in CI
```

## Model licenses

The code is MIT. Model **weights** are pulled at runtime under their own licenses and not
redistributed here: Whisper (MIT/Apache), pyannote diarization (MIT, **HF-gated** — accept the
terms and set `SPEECH_PYANNOTE_HF_TOKEN`), Kokoro TTS (Apache-2.0), and your summarization LLM
under its own terms.

## License

[MIT](LICENSE) © Roy Abes.
