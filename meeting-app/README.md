# meeting-app

A meeting copilot whose **AI brain never sees raw names**. Upload or record a meeting →
**diarized, redacted** transcript + minutes + decisions/actions/risks. Live captions with speaker
labels, a shared **Facilitator** and a private **Advisor** coach, and cross-meeting memory
(registers, decision lineage, full-text search, a knowledge graph).

Part of [**Sealscribe**](../README.md). It's a thin client of
[`speech-service`](../speech-service/) (STT/diarization/summarization/TTS) and
[`privacy-gateway`](../privacy-gateway/) (PII redaction) — it has no model code of its own.

## The privacy boundary

- **Redact → LLM → restore.** Every call to the summarizer and the live copilot goes through the
  privacy-gateway first; the model sees `<PERSON_1>`, never the real name. Names are restored at
  the serialization edge.
- **Redacted-at-rest.** The stored transcript holds only placeholders; the placeholder→name map is
  **AES-256-GCM** encrypted with a key kept **outside** the data dir. `strings data/meetings.db |
  grep -i <name>` returns nothing. `GET /meetings/{id}?redacted=1` returns the PII-free view.
- **Fail-closed.** If redaction is unavailable, a meeting fails (`502`) rather than storing or
  sending cleartext.

## Quick start (stub mode — no GPU, no models, no backends)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
MEETING_DEV_STUB_MODE=true uvicorn app.main:app --port 8090
# open http://localhost:8090  — runs entirely on flagged stub data
```

## Real mode

Point it at a running [`speech-service`](../speech-service/) and
[`privacy-gateway`](../privacy-gateway/):

```bash
export MEETING_DEV_STUB_MODE=false
export MEETING_PLATFORM_BASE_URL=http://localhost:8080     # speech-service
export MEETING_PLATFORM_API_KEY=<your platform key>
export MEETING_REDACT_BASE_URL=http://localhost:8092       # privacy-gateway (required in real mode)
export MEETING_REDACT_API_KEY=<your gateway key>
# optional AI consultant (sends a REDACTED window to a local LLM):
export MEETING_CONSULT_ENABLED=true
export MEETING_FRONTIER_BASE_URL=http://localhost:8000     # any OpenAI-compatible LLM
./scripts/run.sh
```

> **Mic note:** the browser `getUserMedia` API needs a secure context — open the app at
> `http://localhost:8090` (or serve it over HTTPS). A bare LAN-IP `http://` URL blocks the mic.
>
> **Auth note:** meeting-app has no built-in multi-user auth — it's single-tenant (one shared
> store). Don't expose it on an untrusted network without a reverse proxy / auth layer in front.

## Configuration

All settings are environment variables prefixed `MEETING_` (see [`.env.example`](.env.example)).
The redaction dictionary is seeded from [`app/gazetteer.sample.json`](app/gazetteer.sample.json)
and the consultant teams from [`app/personas.sample.yaml`](app/personas.sample.yaml) — both are
generic samples; replace them with your own domain terms/teams (no code change).

## Tests

```bash
pytest -q     # 146 passing in stub mode — GPU-free, runs in CI
```

## License

[MIT](LICENSE) © Roy Abes. The AI brain runs on whatever LLM endpoint you configure, under its own
license; redaction is **pseudonymization** (reversible) — see the [Sealscribe README](../README.md) for
the honest privacy framing.
