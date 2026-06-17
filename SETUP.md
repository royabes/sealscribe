# Setup guide

Sealscribe is three small FastAPI services. You can run the whole stack **with no GPU and no
models** (stub mode) in a couple of minutes, then switch on real models when you're ready.

- **`speech-service`** — STT / diarization / summarization / TTS gateway (port **8080**)
- **`privacy-gateway`** — reversible PII redaction (port **8092**)
- **`meeting-app`** — the meeting copilot UI (port **8090**)

```
meeting-app :8090 ──▶ speech-service :8080
                 └──▶ privacy-gateway :8092
speech-service summarizer ──▶ your local LLM endpoint
```

## Prerequisites

- Python **3.11+** and `git`
- That's it for stub mode. Real mode additionally needs model endpoints / weights (below).

---

## 1. Run it in stub mode (no models, no GPU)

Each service runs independently. Open three terminals (or run them in the background). The pattern
is identical for all three — install the light deps, then start with stub mode on.

**privacy-gateway**
```bash
cd privacy-gateway
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PRIVACY_DEV_STUB_MODE=true uvicorn app.main:app --port 8092
```

**speech-service**
```bash
cd speech-service
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
SPEECH_DEV_STUB_MODE=true uvicorn app.main:app --port 8080
```

**meeting-app** (point it at the two services above)
```bash
cd meeting-app
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
MEETING_DEV_STUB_MODE=true \
MEETING_PLATFORM_BASE_URL=http://localhost:8080 \
MEETING_REDACT_BASE_URL=http://localhost:8092 \
uvicorn app.main:app --port 8090
```

Now open **http://localhost:8090** — every response is flagged `"stub": true`, so you can click
around the whole app without any model. Quick checks:

```bash
curl http://localhost:8080/healthz
curl -F file=@sample.wav http://localhost:8080/v1/audio/transcriptions      # stub transcript
curl -H 'Content-Type: application/json' \
     -d '{"text":"Maria Santos called","reversible":true}' \
     http://localhost:8092/v1/redact                                        # stub redact
```

> Open the meeting UI at `http://localhost:8090` (not a LAN IP) — the browser only allows the
> microphone on `localhost` or over HTTPS.

---

## 2. Switch on real models

Stub mode is `*_DEV_STUB_MODE=true`. Set it to `false` and provide real backends. All config is via
environment variables (see each service's `.env.example`).

**speech-service** — backends are HTTP endpoints or optional local libs (install only what you need):

```bash
export SPEECH_DEV_STUB_MODE=false
export SPEECH_VLLM_ENDPOINT=http://localhost:8001        # a Whisper/ASR server (OpenAI-style)
export SPEECH_WHISPERLIVE_ENDPOINT=ws://localhost:9090   # WhisperLive, for live captions
# summarization routes to any OpenAI-compatible LLM endpoint set in config/models.yaml
# optional local libs:  pip install "pyannote.audio>=3.1" torch torchaudio   (diarization)
#                       pip install kokoro soundfile numpy                    (TTS)
```
Diarization models from pyannote are **HF-gated** — accept the terms on HuggingFace and set
`SPEECH_PYANNOTE_HF_TOKEN`. Anything unconfigured returns an honest `503` (never a fake result).

**privacy-gateway** — name redaction needs the NER models (the deterministic SIN/phone/postal
recognizers work even in stub mode). Install the NER extras or use the `Dockerfile`:
```bash
export PRIVACY_DEV_STUB_MODE=false
# real NER (CPU-ok): pip install span-marker gliner torch onnxruntime spacy
```

**meeting-app** — real mode requires the platform **and** the redactor, plus keys if auth is on:
```bash
export MEETING_DEV_STUB_MODE=false
export MEETING_PLATFORM_BASE_URL=http://localhost:8080
export MEETING_PLATFORM_API_KEY=<your speech-service key>      # if SPEECH_REQUIRE_AUTH=true
export MEETING_REDACT_BASE_URL=http://localhost:8092
export MEETING_REDACT_API_KEY=<your privacy-gateway key>       # if its auth is on
# optional AI consultant (sends a REDACTED window to a local LLM):
export MEETING_CONSULT_ENABLED=true
export MEETING_FRONTIER_BASE_URL=http://localhost:8000         # any OpenAI-compatible LLM
```

A typical local LLM endpoint is [Ollama](https://ollama.com), [vLLM](https://github.com/vllm-project/vllm),
or [llama.cpp](https://github.com/ggerganov/llama.cpp) serving an OpenAI-compatible API.

---

## 3. Docker

`speech-service` and `privacy-gateway` ship Dockerfiles (and speech-service a `docker-compose.yml`)
that bundle the heavier model dependencies. See each service directory.

## Notes

- **Auth:** set `SPEECH_REQUIRE_AUTH=true` / `SPEECH_API_KEYS=...` (and the gateway's keys) to
  require bearer tokens. `meeting-app` has no built-in multi-user auth — don't expose it on an
  untrusted network without a reverse proxy in front.
- **Where data lives:** `meeting-app` stores meetings in `data/meetings.db` (gitignored); the
  redaction-map encryption key auto-generates at `~/.config/meeting-app/redaction.key`, **outside**
  the data dir. Back the key up separately from the DB.
- **Tests:** `pytest -q` in each service runs GPU-free in stub mode (the same thing CI runs).
