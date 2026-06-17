from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Config. All env vars are prefixed PRIVACY_ (see .env.example)."""

    model_config = SettingsConfigDict(env_prefix="PRIVACY_", env_file=".env", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8092

    # true → deterministic floor only (regex + dictionary), flagged stub:true; no ML NER.
    dev_stub_mode: bool = True
    require_auth: bool = True
    api_keys: str = ""                 # comma-separated client keys

    # Name NER (lazy-imported, on-box). When ner_model is set AND not stub, redact()
    # requires it to be present — else an honest 503 (never a name-incomplete leak).
    # Default is the region-neutral multilingual model; swap in a language-specific
    # NER model per deployment if you need higher recall for a particular language.
    ner_model: str = "urchade/gliner_multi-v2.1"
    ner_secondary: str = ""   # optional spaCy/transformer NER booster (per deployment)
    ner_english: str = "urchade/gliner_multi-v2.1"   # canonical pytorch repo (loads on CPU)

    score_threshold: float = 0.0       # low → bias to over-redaction (recall-first)
    mapping_ttl_seconds: int = 3600

    def keys(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
