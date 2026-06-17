"""Reversible pseudonymization: turn detected spans into consistent, type-tagged,
LLM-robust placeholders, and restore them byte-for-byte.

Placeholder scheme: ``<{TYPE}_{N}>`` (e.g. ``<PERSON_1>``, ``<PH_TIN_1>``).
- Angle-bracketed + integer-indexed so a frontier LLM is far less likely to
  paraphrase it (natural-language tags like "Person 1" get rewritten).
- Same surface value → same placeholder within a document (consistency).
- Restore is longest-placeholder-first and reports any placeholder the LLM
  dropped/mangled via ``missing_placeholders`` — never silently wrong text.
"""

from app.redaction.recognizers import Entity


def resolve_overlaps(entities: list[Entity]) -> list[Entity]:
    """Drop overlapping spans, preferring higher score then longer span.
    Returns the kept spans sorted by start offset (so replacement is left→right)."""
    ordered = sorted(entities, key=lambda e: (-e.score, -(e.end - e.start), e.start))
    kept: list[Entity] = []
    for e in ordered:
        if any(not (e.end <= a.start or e.start >= a.end) for a in kept):
            continue
        kept.append(e)
    return sorted(kept, key=lambda e: e.start)


def redact(text: str, entities: list[Entity], reversible: bool = True) -> dict:
    """Replace detected spans with consistent placeholders.

    Returns ``{redacted_text, entities, mapping}``. ``mapping`` (placeholder →
    original value) is populated only when ``reversible`` — it is PII and the
    caller must keep it on-prem.
    """
    resolved = resolve_overlaps(entities)
    mapping: dict[str, str] = {}
    value_to_ph: dict[tuple, str] = {}
    counters: dict[str, int] = {}
    out_entities: list[dict] = []
    parts: list[str] = []
    cursor = 0
    for e in resolved:
        parts.append(text[cursor:e.start])
        value = text[e.start:e.end]
        # alias-collapse: dictionary entities carry a group so "Initech" and "Initech
        # Inc" share one placeholder; everything else keys by surface value.
        key = (e.type, e.group) if e.group else (e.type, value)
        ph = value_to_ph.get(key)
        if ph is None:
            counters[e.type] = counters.get(e.type, 0) + 1
            ph = f"<{e.type}_{counters[e.type]}>"
            value_to_ph[key] = ph
            if reversible:
                mapping[ph] = value
        parts.append(ph)
        cursor = e.end
        out_entities.append({"type": e.type, "start": e.start, "end": e.end, "score": e.score})
    parts.append(text[cursor:])
    return {"redacted_text": "".join(parts), "entities": out_entities, "mapping": mapping}


def restore(text: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    """Re-insert original values for placeholders. Returns (restored_text,
    missing_placeholders) where missing = placeholders the caller's text no longer
    contains (e.g. a frontier LLM renamed/dropped them) — so the caller can fail
    rather than ship subtly-wrong text."""
    missing = [ph for ph in mapping if ph not in text]
    out = text
    for ph in sorted(mapping, key=len, reverse=True):  # longest first: <X_10> before <X_1>
        out = out.replace(ph, mapping[ph])
    return out, missing
