from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Service configuration. All env vars are prefixed SPEECH_ (see .env.example)."""

    model_config = SettingsConfigDict(
        env_prefix="SPEECH_", env_file=".env", extra="ignore"
    )

    # server
    host: str = "0.0.0.0"
    port: int = 8080

    # dev: when true, every capability uses an explicit stub backend (flagged in responses)
    dev_stub_mode: bool = True

    # model registry file
    models_config_path: str = "config/models.yaml"

    # backends (used when dev_stub_mode is false)
    vllm_endpoint: str | None = None
    whisperlive_endpoint: str | None = None
    pyannote_hf_token: str | None = None

    # backends (TTS — used when dev_stub_mode is false and a real TTS engine is active)
    tts_endpoint: str | None = None

    # auth
    require_auth: bool = False
    api_keys: str = ""                  # comma-separated per-app client keys
    admin_api_key: str | None = None    # key for /admin/* (model switching)

    # hardening: per-app rate limiting + quotas (0 disables)
    rate_limit_per_minute: int = 0
    daily_quota: int = 0
    max_upload_mb: int = 256            # max audio upload size, MB (0 = unlimited); ~2.2h of 16kHz mono

    # Long-audio transcription. vLLM's /v1/audio/transcriptions hard-rejects audio
    # over ~25 MB (~13.6 min of 16 kHz mono) with a 400, so audio above this byte
    # threshold is split into `transcription_window_s` windows, transcribed
    # concurrently (large-v3 RTF on the GPU is ~0.05), and the segments merged with
    # their time offsets. 0 disables chunking (single-shot, original behaviour).
    transcription_chunk_bytes: int = 20 * 1024 * 1024   # 20 MB — safely under vLLM's cap
    transcription_window_s: float = 540.0               # 9 min/window (~17 MB at 16 kHz mono)
    transcription_chunk_concurrency: int = 3            # parallel windows per request
    transcription_window_retries: int = 1               # per-window retries on transient backend errors
    transcription_window_retry_backoff_s: float = 0.5   # base backoff between window retries
    vllm_timeout_s: float = 120.0                       # read timeout per vLLM call

    def client_keys(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
