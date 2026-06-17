# speech-service gateway. The heavy ML runs in separate backends (vLLM / WhisperLive
# / TTS) that this gateway proxies to over HTTP, so the image stays slim. For
# in-process backends (whisperx / kokoro / pyannote) build a variant that also
# `pip install`s those extras (see requirements.txt notes).
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY config ./config

ENV SPEECH_HOST=0.0.0.0 \
    SPEECH_PORT=8080 \
    SPEECH_WORKERS=1
EXPOSE 8080

# Readiness probe: the gateway is up and can report backend config.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8080/readyz').status==200 else 1)"

# One async worker handles many concurrent requests without blocking (async I/O +
# threaded ML offload). Scale across cores with SPEECH_WORKERS, but note the
# in-memory rate limiter is then per-worker (use a shared store for global limits).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${SPEECH_PORT:-8080} --workers ${SPEECH_WORKERS:-1}"]
