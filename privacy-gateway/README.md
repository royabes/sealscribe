# privacy-gateway

A **local, standalone, stateless PII-redaction service**. Any app that wants to use an external
API or a frontier model calls this to **redact → call out → restore**: PII is replaced with
reversible on-prem placeholders before text leaves the box, and the real values are re-inserted
locally on the way back. **The placeholder→PII mapping never leaves the machine** — the engine
keeps no state; each request carries its own dictionary.

This is what lets you use a powerful cloud model *without* handing it real names: the model only
ever sees `<PERSON_1>`, you restore the names on your side. Part of
[**Sealscribe**](../README.md), but **independently usable** in front of any LLM.

## API
- `POST /v1/redact` — `{text, custom_terms?, reversible?, mode?, entities?}` →
  `{redacted_text, entities[], mapping_id, stub}`. People / orgs / IDs become `<PERSON_1>`,
  `<ORGANIZATION_1>`, `<ID_1>`, … . Send `redacted_text` to the model; keep `mapping_id`.
- `POST /v1/redact/restore` — `{mapping_id, text}` → `{text, missing_placeholders}`.
  Re-inserts real values; `missing_placeholders` flags anything the model mangled (never silently
  wrong).
- `GET /healthz`, `GET /readyz`.

## Run (dev — no ML deps, GPU-free)
```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
PRIVACY_DEV_STUB_MODE=true PRIVACY_REQUIRE_AUTH=false ./scripts/run.sh   # or uvicorn app.main:app --port 8092
pytest -q
```
In stub mode the **deterministic floor** (regex/checksum ID & pattern recognizers + the dictionary)
runs, flagged `stub:true`; the name NER is off. In real mode with the NER **configured but absent**,
`/v1/redact` returns **503** — never a name-incomplete (leaky) redaction.

## Real mode (name redaction)
Name detection uses a **multilingual** name-NER ([GLiNER](https://github.com/urchade/GLiNER)),
optionally unioned with additional language-specific models, biased to over-redact. Install the
NER extras (`pip install gliner span-marker torch onnxruntime spacy`) or use the `Dockerfile`. The
recognizers and NER models are **configurable** (`PRIVACY_*` env / `config.py`) — bring your own
region's ID/phone/postal recognizers and the name model that fits your users.

## Design
- **Engine in the service, policy in the client.** Each app holds its own dictionary and passes
  `custom_terms`; the service is stateless and multi-tenant.
- **Recall-first / over-redact bias.** Checksums are score-*boosters*, never rejecters — a garbled
  ID still gets redacted.
- **Pure-Python core** (recognizers, reversible pseudonymization, dictionary) is fully CI-tested;
  the NER is the only heavy dependency.

## License
[MIT](LICENSE). Redaction is **pseudonymization** (reversible) — see the
[Sealscribe README](../README.md) for the honest privacy framing. NER model weights are downloaded
at runtime under their own licenses and not redistributed here.
