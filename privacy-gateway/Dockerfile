# privacy-gateway — local PII redaction service. CPU-only (no GPU), so it's a good
# neighbour beside the speech vLLMs. The deterministic floor + dictionary + reversible
# engine are pure Python; the name NER (GLiNER multilingual + optional SpanMarker) is
# the only heavy dep and is lazy-imported. NER weights download on first /v1/redact —
# mount the HF cache so it's fetched once.
FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# CPU torch + the name-NER libs (heavy). torch from the CPU index (works on aarch64).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir span-marker gliner onnxruntime
# Optional secondary (best-effort): calamanCy. Non-fatal if it can't resolve.
RUN pip install --no-cache-dir "spacy==3.7.5" calamancy || \
    echo ">> calamanCy secondary NER unavailable — span-marker + GLiNER are sufficient"

COPY app ./app

ENV PRIVACY_HOST=0.0.0.0 PRIVACY_PORT=8092
EXPOSE 8092
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8092/healthz').status==200 else 1)"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PRIVACY_PORT:-8092}"]
