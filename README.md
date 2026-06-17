# `▁▃▅█▅▃▁`  Sealscribe

> **Own your meetings. Free, self-hosted, private — no subscription, no cloud.**
> Transcribe, diarize, summarize, and run a meeting copilot **entirely on your own machine.**
> Want a frontier model's depth? A built-in privacy gateway redacts names first.

[![License: MIT](https://img.shields.io/badge/License-MIT-5BA8A0.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3B4A6B.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-297%20passing-5BA8A0.svg?style=flat-square)](#)
[![Self-hosted](https://img.shields.io/badge/cloud-optional-7A8290.svg?style=flat-square)](#)

**Sealscribe** is a free, self-hosted alternative to subscription meeting tools — your audio and
transcripts never leave your box, and you don't pay a monthly fee to read your own notes.

![Sealscribe — voice in, redacted out, restored on your side; the model only ever sees pseudonyms](docs/architecture.png)

> [!NOTE]
> The redaction here is **pseudonymization, not anonymization** — placeholders are reversible by
> design and the client holds the mapping. Treat it as defense-in-depth (on-device + local LLM +
> encrypted-at-rest + fail-closed), not a guarantee of anonymity.

---

## Why self-host it?

| | **Sealscribe** | Typical SaaS / device meeting tools |
|---|---|---|
| **Cost** | Free (MIT) — you bring the compute | Monthly subscription / per-seat, or a device to buy |
| **Where your data lives** | On your machine. Nothing leaves by default | Uploaded to their cloud |
| **Used to train their models?** | No — it's your box | Often, depending on the plan |
| **Self-hosted** | Yes | No |
| **Open source** | Yes (audit + extend it) | No |
| **Frontier models** | Optional — and PII is **redacted first** | Their cloud, your raw data |
| **Lock-in** | None — own the data + the code | Export limits, account required |

You give up nothing technical: it transcribes, diarizes (incl. **live** speaker labels),
summarizes, extracts decisions/actions/risks, and runs a meeting copilot.

## The three services

| Service | What it is |
|---|---|
| **[`speech-service`](speech-service/)** | One **OpenAI-compatible** self-hosted gateway: STT (Whisper), batch **and stable streaming** speaker diarization, local-LLM summarization, and TTS (Kokoro). Config-driven model registry, honest stub mode, fail-closed `503`s. |
| **[`privacy-gateway`](privacy-gateway/)** | A **stateless, reversible** PII-redaction service: redact → call any LLM → restore. `<TYPE_n>` placeholders, **the client owns the mapping**, fail-closed. Configurable recognizers + **multilingual** name NER. |
| **[`meeting-app`](meeting-app/)** | A meeting copilot whose **AI brain never sees raw names** (redact → local LLM → restore). Transcripts **encrypted at rest** (AES-256-GCM, key kept outside the data dir). Live captions + speaker labels, a shared **Facilitator** and a private **Advisor** coach, cross-meeting decision/action/risk registers, decision lineage, FTS, and a knowledge graph. |

`speech-service` is a reusable backend; `privacy-gateway` is **independently usable** (put it in
front of any LLM); `meeting-app` consumes both.

## Why it exists

Meeting-AI tools want a subscription *and* your conversations in their cloud. Sealscribe wants
neither:

- **It's yours.** Self-hosted and MIT — no subscription, no per-seat fee, no account, no vendor.
- **Private by default.** Local STT + local LLM. Your audio and transcripts stay on your machine.
- **Cloud on your terms.** When you *do* want a frontier model's depth, the **privacy gateway
  redacts PII first** — the powerful model gets pseudonyms (`<PERSON_1>`), and you restore the
  names locally. Power without the exposure.
- **Redacted at rest.** The stored transcript holds only placeholders; names are re-inserted at
  read time. `strings meetings.db | grep -i <name>` returns nothing.
- **Fail-closed.** If redaction can't run, the data doesn't move — a `502`, not a silent leak.

## Quick start — runs with **zero models**, no GPU

Every service ships a **stub mode** that returns flagged fake data, so you can run the whole stack
before installing a single model. Full walkthrough: **[SETUP.md](SETUP.md)**.

```bash
git clone <this-repo> && cd <this-repo>/privacy-gateway
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PRIVACY_DEV_STUB_MODE=true uvicorn app.main:app --port 8092
#  → http://localhost:8092 ; every response carries "stub": true  (same pattern for the other two)
```

`pip install -r requirements.txt` is intentionally **light** — the heavy ML engines
(torch / pyannote / Whisper / Kokoro / NER) are lazy-imported and only needed for **real mode**.

```
meeting-app  :8090 ──▶ speech-service :8080  (STT · diarize · summarize · TTS · /v1/realtime)
                  └──▶ privacy-gateway :8092  (redact · restore)
speech-service summarizer ──▶ your local LLM endpoint (e.g. Ollama / vLLM / llama.cpp)
```

## How the redaction works (so it isn't hand-waving)

`privacy-gateway` layers three things: a deterministic floor (regex + checksum recognizers for IDs,
phone numbers, postal codes — extend them for your region), a **multilingual** name NER
([GLiNER](https://github.com/urchade/GLiNER), optionally unioned with language-specific models),
biased to over-redact, and a client-supplied custom-term dictionary. Configured-but-missing NER
returns a `503` (recall-first, never a silent partial redaction); restore reports
`missing_placeholders` rather than ship subtly-wrong text.

## How it compares (open-source landscape)

No single OSS project occupies this niche. All-in-one OpenAI-compatible STT/TTS servers
([speaches](https://github.com/speaches-ai/speaches),
[LocalAI](https://github.com/mudler/LocalAI)) have **no diarization**; streaming-diarization
servers ([WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit)) have **no TTS or
summarization**; local notetakers ([Meetily](https://github.com/Zackriya-Solutions/meetily),
[Hyprnote/anarlog](https://github.com/fastrepl/anarlog)) feed the LLM the **raw transcript** with
no redaction boundary; reversible-redaction tools
([Presidio](https://github.com/microsoft/presidio),
[LLM Guard](https://github.com/protectai/llm-guard)) keep **server-side state** and have **no
concept of speech**. Sealscribe's wedge is a reversible redaction boundary carried **through** a
free, self-hosted voice + meeting pipeline.

## Model licenses (you bring the models)

The **code** is MIT. Model **weights** are downloaded at runtime from your own HuggingFace/endpoint
under **their own licenses**, and are not redistributed here: Whisper (MIT/Apache), pyannote
diarization (MIT, **HF-gated** — accept terms + supply a token), Kokoro TTS (Apache-2.0), GLiNER
(Apache-2.0), and your chosen summarization LLM under its own terms. See each service README.

## License

[MIT](LICENSE) © Roy Abes. Built on the shoulders of Whisper, pyannote, Kokoro, GLiNER, and
Presidio-class tooling — thank you to those communities.
