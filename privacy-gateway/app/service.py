"""Redaction service: deterministic recognizers + client dictionary + name NER →
reversible pseudonymization. The deterministic floor + dictionary are pure Python
(always on); the name NER is lazy-imported and, when configured but absent, yields an
honest 503 rather than a name-incomplete (leaky) redaction.
"""

import asyncio

from fastapi import HTTPException


class BackendNotConfigured(HTTPException):
    def __init__(self, detail: str):
        super().__init__(status_code=503, detail=detail)


def _model_opt(settings) -> dict:
    return {
        "ner_model": settings.ner_model or None,
        "ner_secondary": settings.ner_secondary or None,
        "ner_english": settings.ner_english or None,
    }


async def redact(
    text: str,
    settings,
    store,
    *,
    entities: list[str] | None = None,
    mode: str = "replace",
    reversible: bool = True,
    score_threshold: float = 0.0,
    custom_terms: list | None = None,
    return_mapping: bool = False,
) -> dict:
    from app.redaction import dictionary as _dict
    from app.redaction import ner as _ner
    from app.redaction import pseudonymize as _pseudo
    from app.redaction import recognizers as _recog

    if not (text or "").strip():
        raise HTTPException(status_code=422, detail="text is required")

    spans = _recog.detect_pattern_entities(text, score_threshold)
    if custom_terms:
        terms = [
            _dict.CustomTerm(
                canonical=t.canonical, type=t.type, aliases=tuple(t.aliases),
                match_mode=t.match_mode, case_sensitive=t.case_sensitive,
                enabled=t.enabled, score=t.score, group=(t.group or ""),
            )
            for t in custom_terms
        ]
        spans += _dict.detect_custom_entities(text, terms)

    stub = settings.dev_stub_mode
    mo = _model_opt(settings)
    if not stub and mo.get("ner_model"):
        try:
            spans += await asyncio.to_thread(_ner.detect_name_entities, text, mo)
        except _ner.NerUnavailable as exc:
            raise BackendNotConfigured(f"redaction NER unavailable: {exc}") from exc
        except Exception as exc:  # model load / inference failure → honest 503
            raise BackendNotConfigured(f"redaction NER backend error: {exc}") from exc

    if entities:
        allow = set(entities)
        spans = [e for e in spans if e.type in allow]

    result = _pseudo.redact(text, spans, reversible=(reversible and mode == "replace"))
    if return_mapping:
        # Hand the map to the caller; keep NO server copy (stays stateless for at-rest use).
        mapping_id, inline_mapping = None, (result["mapping"] or None)
    else:
        mapping_id = store.put(result["mapping"]) if result["mapping"] else None
        inline_mapping = None
    return {
        "redacted_text": result["redacted_text"],
        "entities": result["entities"],
        "entity_count": len(result["entities"]),
        "mapping_id": mapping_id,
        "mapping": inline_mapping,
        "model": "privacy-gateway",
        "stub": stub,
    }


async def restore(mapping_id: str, text: str, store) -> dict:
    from app.redaction import pseudonymize as _pseudo

    mapping = store.get(mapping_id)
    if mapping is None:
        raise HTTPException(status_code=404, detail="mapping_id not found or expired")
    restored_text, missing = _pseudo.restore(text, mapping)
    return {
        "text": restored_text,
        "restored": len(mapping) - len(missing),
        "missing_placeholders": missing,
    }
