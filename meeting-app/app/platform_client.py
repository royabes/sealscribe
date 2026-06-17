"""Thin client for the speech-service platform.

In dev_stub_mode every call returns explicit, **flagged** stub data so meeting-app
runs end-to-end without the platform. In real mode it calls the platform's
OpenAI-compatible endpoints and raises PlatformError on any failure (never fakes data).
"""

import json
import re
import time

import httpx

from app.config import Settings


class PlatformError(Exception):
    pass


_EXTRACT_SYSTEM = (
    "You are a meeting analyst. From the transcript, extract structured records as a SINGLE "
    "JSON object with keys 'decisions', 'actions', 'risks'.\n"
    "decisions: [{text, owner, due, done_criterion, status}] — text = the decision in one "
    "sentence; owner = the responsible person's name or null; due = a date or null; status = "
    "'decided' | 'deferred' | 'open'.\n"
    "actions: [{text, owner, due}].\n"
    "risks: [{text, severity, owner, mitigation}] — severity = 'low' | 'medium' | 'high'.\n"
    "Use ONLY what was actually said; use null for anything not stated; NEVER invent an owner, "
    "date, or number. Output ONLY the JSON object — no prose, no markdown."
)

_OPAQUE_CLAUSE = (
    " The bracketed identifiers like <PERSON_1> or <PH_TIN_1> are opaque tokens; "
    "copy them EXACTLY and do not rename, translate, expand, or invent them."
)

_STUB_RECORDS = {
    "decisions": [{"text": "[stub] proceed with the plan", "owner": None, "due": None,
                   "done_criterion": None, "status": "open"}],
    "actions": [{"text": "[stub] follow up on item one", "owner": None, "due": None}],
    "risks": [],
}


def _extract_json_object(content: str) -> dict | None:
    """Pull the first JSON object out of an LLM reply — tolerates ```json fences and
    surrounding prose. Returns None if nothing parses."""
    s = (content or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if fence:
        s = fence.group(1).strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(s[start:end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _parse_records(content: str) -> dict:
    obj = _extract_json_object(content) or {}
    return {
        k: (obj.get(k) if isinstance(obj.get(k), list) else [])
        for k in ("decisions", "actions", "risks")
    }


# Prompts for the opt-in frontier summarizer (the local platform builds these itself).
_FRONTIER_PROMPTS = {
    "minutes": "Write concise meeting minutes (key decisions and discussion points) from the transcript below.",
    "actions": "Extract a bulleted list of action items (owner and task) from the transcript below.",
    "summary": "Write a concise summary of the transcript below.",
}


class PlatformClient:
    def __init__(self, settings: Settings, dictionary=None):
        self.s = settings
        self._dictionary = dictionary  # DictionaryStore (companies/projects/custom terms)

    def _headers(self) -> dict:
        h = {}
        if self.s.platform_api_key:
            h["Authorization"] = f"Bearer {self.s.platform_api_key}"
        return h

    def _url(self, path: str) -> str:
        return f"{self.s.platform_base_url.rstrip('/')}{path}"

    def transcribe(self, audio: bytes, model: str | None = None, language: str | None = None) -> dict:
        if self.s.dev_stub_mode:
            return {
                "text": "Hello team. Let's start. Agenda item one.",
                "segments": [
                    {"start": 0.0, "end": 2.0, "text": "Hello team."},
                    {"start": 2.0, "end": 4.0, "text": "Let's start."},
                    {"start": 4.0, "end": 6.0, "text": "Agenda item one."},
                ],
                "stub": True,
            }
        data = {}
        if model:
            data["model"] = model
        if language:
            data["language"] = language
        return self._post("/v1/audio/transcriptions", files={"file": ("audio", audio)}, data=data)

    def diarize(self, audio: bytes, num_speakers: int | None = None) -> dict:
        if self.s.dev_stub_mode:
            return {
                "segments": [
                    {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.0},
                    {"speaker": "SPEAKER_01", "start": 2.0, "end": 4.0},
                    {"speaker": "SPEAKER_00", "start": 4.0, "end": 6.0},
                ],
                "num_speakers": num_speakers or 2,
                "stub": True,
            }
        data = {}
        if num_speakers:
            data["num_speakers"] = str(num_speakers)
        return self._post("/v1/diarize", files={"file": ("audio", audio)}, data=data)

    def summarize(self, text: str, style: str = "minutes", already_redacted: bool = False) -> dict:
        """Summarize. `already_redacted` (the redacted-at-rest ingest path) means the text is
        ALREADY placeholdered — run the LLM with NO re-redaction and NO restore, instructing it
        to copy the opaque tokens, so the summary stays redacted."""
        if self.s.dev_stub_mode:
            if style == "actions":
                return {"summary": "- Follow up on agenda item one\n- Schedule the next meeting", "stub": True}
            return {"summary": f"[stub minutes] Discussed {len(text)} characters of transcript.", "stub": True}
        if self.s.summarizer == "frontier":
            if already_redacted:
                instruction = _FRONTIER_PROMPTS.get(style, _FRONTIER_PROMPTS["summary"])
                res = self.frontier_chat(f"You are a meeting assistant. {instruction}", text,
                                         redact=False, opaque_tokens=True)
                return {"summary": res["content"], "stub": False, "redaction": None}
            return self._summarize_frontier(text, style)
        # platform summarizer: it just summarizes whatever text it's given (already redacted here)
        return self._post_json("/v1/summarize", {"text": text, "style": style})

    # --- local PII redaction via the privacy-gateway service (keeps PII on-prem) ---
    def _redact_url(self, path: str) -> str:
        base = (self.s.redact_base_url or self.s.platform_base_url).rstrip("/")
        return f"{base}{path}"

    def _redact_headers(self) -> dict:
        key = self.s.redact_api_key or self.s.platform_api_key
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _redact_post(self, path: str, body: dict) -> dict:
        return self._send(path, lambda: httpx.post(
            self._redact_url(path), json=body,
            headers=self._redact_headers(), timeout=self.s.request_timeout,
        ))

    def redact(self, text: str, reversible: bool = True, return_mapping: bool = False) -> dict:
        """Redact PII via the privacy-gateway. Returns {redacted_text, mapping_id, ...}.
        With `return_mapping`, the placeholder→value map comes back INLINE (mapping_id=None,
        no server copy) for the caller to persist encrypted (redacted-at-rest). The user
        dictionary (companies/projects/custom terms) is sent as custom_terms."""
        body = {"text": text, "reversible": reversible}
        if return_mapping:
            body["return_mapping"] = True
        if self._dictionary is not None:
            terms = self._dictionary.to_custom_terms()
            if terms:
                body["custom_terms"] = terms
        return self._redact_post("/v1/redact", body)

    def restore(self, mapping_id: str, text: str) -> dict:
        """Re-insert the real values for placeholders the gateway redacted."""
        return self._redact_post("/v1/redact/restore", {"mapping_id": mapping_id, "text": text})

    def tts(self, text: str) -> bytes:
        """Synthesize speech via the platform's Kokoro /v1/audio/speech → WAV bytes.
        Raises PlatformError on failure (the consultant treats voice as best-effort)."""
        base = (self.s.tts_base_url or self.s.platform_base_url).rstrip("/")
        url = f"{base}/v1/audio/speech"
        key = self.s.tts_api_key or self.s.platform_api_key
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        body = {"model": self.s.tts_model, "input": text,
                "voice": self.s.tts_voice, "response_format": "wav"}
        try:
            r = httpx.post(url, json=body, headers=headers, timeout=self.s.request_timeout)
            r.raise_for_status()
            return r.content
        except httpx.HTTPError as e:
            raise PlatformError(f"tts failed: {e}") from e

    def frontier_chat(self, system: str, user: str, *, redact: bool = True,
                      system_suffix_fn=None, opaque_tokens: bool = False) -> dict:
        """Call the EXTERNAL/local OpenAI-compatible frontier LLM directly (never via the
        platform), with the redact -> call -> restore privacy sandwich. Shared by the
        frontier summarizer and the AI consultant.

        Privacy (when `redact` and redact_before_frontier, the default): the `user`
        content is stripped to on-prem placeholders BEFORE leaving the box and the real
        values are re-inserted locally on return. FAIL-CLOSED on TWO conditions — if
        redaction is unavailable, OR the gateway is in stub mode (stub:true == name NER
        did not run) while meeting-app itself is not in stub mode — we refuse to send.

        Returns {content, stub, redaction, missing_placeholders}.
        """
        if not self.s.frontier_base_url:
            raise PlatformError("frontier LLM requested but MEETING_FRONTIER_BASE_URL is not set")

        mapping_id = None
        redaction_meta = None
        if redact and self.s.redact_before_frontier:
            try:
                red = self.redact(user, reversible=True)
                redacted = red["redacted_text"]
                mapping_id = red.get("mapping_id")
            except (PlatformError, KeyError, TypeError) as e:
                # Never fall through to the frontier with raw PII.
                raise PlatformError(
                    f"redaction unavailable; refusing to send the raw text to the frontier ({e})"
                ) from e
            # stub:true means the gateway skipped name NER (regex/dictionary floor only);
            # a conversational name could slip through. Refuse unless we're ourselves stubbed.
            if red.get("stub") and not self.s.dev_stub_mode:
                raise PlatformError(
                    "privacy-gateway is in stub mode (name NER did not run); "
                    "refusing to send the text to the frontier"
                )
            redaction_meta = {
                "applied": True,
                "entity_count": red.get("entity_count", 0),
                "types": sorted({e["type"] for e in red.get("entities", [])}),
            }
            user = redacted
            system += _OPAQUE_CLAUSE
            # Team routing runs HERE — on the redacted window only, never raw PII.
            if system_suffix_fn is not None:
                system += system_suffix_fn(user)
        elif opaque_tokens:
            # Pre-redacted input (the at-rest ingest path): no redact/restore here, but the
            # text already holds placeholders, so still instruct the model to preserve them.
            system += _OPAQUE_CLAUSE

        body = {
            "model": self.s.frontier_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = self._headers()
        if self.s.frontier_api_key:
            headers["Authorization"] = f"Bearer {self.s.frontier_api_key}"
        url = f"{self.s.frontier_base_url.rstrip('/')}/v1/chat/completions"
        data = self._send(
            "frontier /v1/chat/completions",
            lambda: httpx.post(url, json=body, headers=headers, timeout=self.s.request_timeout),
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise PlatformError(f"frontier LLM returned an unexpected response: {e}") from e
        missing: list[str] = []
        if mapping_id:
            restored = self.restore(mapping_id, content)  # re-insert real values locally
            content = restored["text"]
            missing = restored.get("missing_placeholders", [])
        return {"content": content, "stub": False, "redaction": redaction_meta,
                "missing_placeholders": missing}

    def _summarize_frontier(self, text: str, style: str) -> dict:
        """Opt-in premium minutes via the frontier LLM — a thin caller of frontier_chat."""
        instruction = _FRONTIER_PROMPTS.get(style, _FRONTIER_PROMPTS["summary"])
        res = self.frontier_chat(f"You are a meeting assistant. {instruction}", text, redact=True)
        return {"summary": res["content"], "stub": False, "redaction": res["redaction"]}

    def extract_records(self, transcript: str, already_redacted: bool = False) -> dict:
        """Extract structured {decisions, actions, risks} from a transcript via the LLM.
        `already_redacted` (ingest path) means the text is placeholdered — skip re-redaction,
        keep placeholders. BEST-EFFORT: a malformed reply, a down redactor, or no frontier all
        degrade to empty records — extraction never fails the meeting."""
        if self.s.dev_stub_mode:
            return {k: list(v) for k, v in _STUB_RECORDS.items()}
        try:
            res = self.frontier_chat(_EXTRACT_SYSTEM, transcript,
                                     redact=not already_redacted, opaque_tokens=already_redacted)
        except PlatformError:
            return {"decisions": [], "actions": [], "risks": []}
        return _parse_records(res.get("content", ""))

    # --- transport ---
    def _post(self, path: str, files: dict, data: dict) -> dict:
        return self._send(path, lambda: httpx.post(
            self._url(path), files=files, data=data,
            headers=self._headers(), timeout=self.s.request_timeout,
        ))

    def _post_json(self, path: str, body: dict) -> dict:
        return self._send(path, lambda: httpx.post(
            self._url(path), json=body,
            headers=self._headers(), timeout=self.s.request_timeout,
        ))

    def _send(self, path: str, send) -> dict:
        """Issue one request via `send`, retrying transient failures.

        Retries connection/timeout/network errors and 5xx responses up to
        `request_retries` times (exponential backoff). A 4xx is a permanent
        client error and is raised immediately. Any final failure surfaces as
        PlatformError — never fabricated data (callers map it to HTTP 502).
        """
        attempts = self.s.request_retries + 1
        last_exc: Exception | None = None
        for i in range(attempts):
            try:
                r = send()
                r.raise_for_status()
                return r.json()
            except httpx.HTTPStatusError as e:
                status = e.response.status_code if e.response is not None else None
                if status is not None and status < 500:
                    raise PlatformError(f"{path} failed: {e}") from e
                last_exc = e  # 5xx → transient, retry
            except httpx.HTTPError as e:
                last_exc = e  # connection/timeout/network → transient, retry
            if i < attempts - 1 and self.s.retry_backoff > 0:
                time.sleep(self.s.retry_backoff * (2 ** i))
        raise PlatformError(f"{path} failed after {attempts} attempts: {last_exc}") from last_exc
