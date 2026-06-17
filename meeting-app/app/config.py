from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_DATA = Path(__file__).resolve().parent.parent / "data"
_APP = Path(__file__).resolve().parent   # shipped sample seed files live alongside the package


class Settings(BaseSettings):
    """Config. All env vars are prefixed MEETING_ (see .env.example)."""

    model_config = SettingsConfigDict(
        env_prefix="MEETING_", env_file=".env", extra="ignore"
    )

    host: str = "0.0.0.0"
    port: int = 8090

    # Optional shared-secret HTTP Basic auth over ALL routes except /healthz. None/empty =
    # no auth (single-user/localhost default). meeting-app has NO other access control and
    # binds to all interfaces, so set MEETING_ACCESS_TOKEN before exposing it on a LAN. Any
    # username; the password must equal this token.
    access_token: str | None = None

    # When true, the browser connects to a SAME-ORIGIN WebSocket (/v1/realtime) that this app
    # proxies to realtime_ws_url. Required when serving over HTTPS — an https page cannot open
    # an insecure ws:// to the gateway (mixed content) — and it lets the access gate cover the
    # live stream too. When false, the browser connects to realtime_ws_url directly.
    realtime_proxy: bool = False

    # true → platform calls return flagged stub data (run without speech-service)
    dev_stub_mode: bool = True

    # speech-service platform
    platform_base_url: str = "http://localhost:8080"
    platform_api_key: str | None = None
    # Generous, because a long meeting fans out into several transcription windows
    # server-side (the gateway chunks audio past vLLM's ~13.6 min cap) plus diarization.
    request_timeout: float = 300.0

    # Retry policy for transient platform failures (connection/timeout/5xx).
    # request_retries = extra attempts after the first; 4xx is never retried.
    request_retries: int = 2
    retry_backoff: float = 0.5  # base seconds; exponential between attempts

    # Summarization tier. "platform" (default) = the local speech-service /v1/summarize.
    # "frontier" = an EXTERNAL OpenAI-compatible LLM (Claude/DeepSeek/GPT) called
    # directly by meeting-app for premium minutes — opt-in, never via the local platform.
    summarizer: str = "platform"
    frontier_base_url: str | None = None
    frontier_api_key: str | None = None
    frontier_model: str = "gpt-4o-mini"

    # Redact PII via the privacy-gateway service BEFORE sending a transcript to the
    # external frontier summarizer, then restore on return. Fail-closed: if redaction
    # is unavailable, refuse to send raw text to the frontier (degrade, never leak).
    redact_before_frontier: bool = True
    # The standalone privacy-gateway (POST /v1/redact + /restore). Falls back to
    # platform_base_url if unset (back-compat during migration).
    redact_base_url: str | None = None
    redact_api_key: str | None = None

    # User-editable redaction dictionary (your organizations/projects/custom terms).
    # Seeded from the sample gazetteer on first run; passed to /v1/redact as custom_terms.
    # Replace gazetteer.sample.json with your own domain terms (or point at your own file).
    dictionary_path: str = str(_DATA / "dictionary.json")
    gazetteer_path: str = str(_APP / "gazetteer.sample.json")

    # Live (real-time) meeting: the gateway's /v1/realtime WebSocket the browser connects
    # to. The gateway proxies WhisperLive (captions) AND runs the stable streaming diarizer,
    # so each frame carries a live speaker label. Point this at the gateway, NOT WhisperLive
    # directly (ws://host:9090 gives captions but no speaker labels). Empty → Live tab hidden.
    realtime_ws_url: str = "ws://localhost:8085/v1/realtime"

    # Durable meeting store (SQLite). The cross-meeting memory / RAG / knowledge-graph
    # layers will live in this same file. ":memory:" → ephemeral (tests).
    db_path: str = str(_DATA / "meetings.db")

    # Redacted-at-rest: the per-meeting placeholder→value map is encrypted (AES-256-GCM)
    # before it touches disk. The key lives OUTSIDE data/ so a backup of data/ can't grab
    # key + ciphertext together. env MEETING_REDACTION_KEY (base64 32 bytes) wins; else a
    # 0600 keyfile (auto-generated on first run).
    redaction_key: str | None = None
    redaction_keyfile: str | None = None    # default ~/.config/meeting-app/redaction.key

    # AI consultant participant (Facilitator). Opt-in. The brain is the configured frontier
    # LLM (point MEETING_FRONTIER_BASE_URL at the local GPU host Gemma for live speed); every
    # call still goes through the privacy-gateway redactor first (fail-closed).
    consult_enabled: bool = False
    consult_window_chars: int = 4000   # cap the transcript window sent per consult request
    # Agent-team registry (specialized consultant personas, routed by topic keywords on the
    # REDACTED window). Editing this file adds a team — no code change.
    personas_path: str = str(_APP / "personas.sample.yaml")

    # Consultant voice (Kokoro TTS via the platform's /v1/audio/speech). Endpoint/key fall
    # back to the platform's. Voice is per-request (the UI toggle), default OFF.
    tts_base_url: str | None = None
    tts_api_key: str | None = None
    tts_model: str = "kokoro"
    tts_voice: str = "af_heart"


@lru_cache
def get_settings() -> Settings:
    return Settings()
