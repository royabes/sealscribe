from pydantic import BaseModel


class CustomTermIn(BaseModel):
    canonical: str
    type: str = "CUSTOM"                   # COMPANY | PROJECT | PERSON | LOCATION | CUSTOM
    aliases: list[str] = []
    match_mode: str = "phrase"             # "exact" | "phrase"
    case_sensitive: bool = False
    enabled: bool = True
    score: float = 1.0
    group: str | None = None


class RedactRequest(BaseModel):
    text: str
    language: str = "auto"
    entities: list[str] | None = None      # optional allow-list; None = all recognizers
    mode: str = "replace"                  # replace (pseudonym) | mask | hash | redact
    reversible: bool = True
    score_threshold: float = 0.0
    custom_terms: list[CustomTermIn] | None = None   # client-owned dictionary
    # True → return the placeholder→value map INLINE and keep NO server copy (the caller
    # owns + persists it, e.g. encrypted at rest). False (default) → server-held mapping_id.
    return_mapping: bool = False


class RedactEntity(BaseModel):
    type: str
    start: int
    end: int
    score: float


class RedactResponse(BaseModel):
    redacted_text: str
    entities: list[RedactEntity]
    entity_count: int
    mapping_id: str | None = None
    mapping: dict | None = None      # set only when return_mapping=True (inline, no server copy)
    model: str
    stub: bool = False


class RestoreRequest(BaseModel):
    mapping_id: str
    text: str


class RestoreResponse(BaseModel):
    text: str
    restored: int
    missing_placeholders: list[str] = []
