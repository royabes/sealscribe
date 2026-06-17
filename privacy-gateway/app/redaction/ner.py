"""Name-NER augmentation (lazy-imported, on-box only).

The leak-critical axis is PERSON/LOCATION names, which deterministic regex can't
catch. We union one or more local NER models — a primary model (configurable per
deployment; e.g. a multilingual gliner or a language-specific SpanMarker model)
plus an optional spaCy secondary — and take the UNION of spans (bias to
over-redact). These pull torch/transformers, so they're absent in CI: the primary
raises NerUnavailable → the service answers an honest 503 rather than returning a
name-incomplete (leaky) redaction. The secondary is best-effort.
"""

from functools import lru_cache

from app.redaction.recognizers import Entity

# NER label → our entity type.
_LABEL_MAP = {
    "PER": "PERSON", "PERSON": "PERSON",
    "LOC": "LOCATION", "GPE": "LOCATION", "FAC": "LOCATION",
    "ORG": "ORGANIZATION", "ORGANIZATION": "ORGANIZATION",
}


class NerUnavailable(RuntimeError):
    """The required NER model/library isn't available on this host."""


@lru_cache(maxsize=2)
def _load_span_marker(model_id: str):
    try:
        from span_marker import SpanMarkerModel
    except ImportError as exc:
        raise NerUnavailable(f"span_marker not installed: {exc}") from exc
    return SpanMarkerModel.from_pretrained(model_id)


@lru_cache(maxsize=2)
def _load_spacy(model_id: str):
    try:
        import spacy
    except ImportError as exc:
        raise NerUnavailable(f"spaCy not installed: {exc}") from exc
    return spacy.load(model_id)


@lru_cache(maxsize=2)
def _load_gliner(model_id: str):
    try:
        from gliner import GLiNER
    except ImportError as exc:
        raise NerUnavailable(f"gliner not installed: {exc}") from exc
    try:
        return GLiNER.from_pretrained(model_id)
    except Exception as exc:  # bad repo / missing model file → best-effort, never 503
        raise NerUnavailable(f"gliner model '{model_id}' failed to load: {exc}") from exc


_GLINER_LABELS = ["person", "location", "organization"]


def _gliner_spans(model_id: str, text: str) -> list[Entity]:
    # Multilingual names + ORGANIZATIONS a language-specific primary model may miss.
    # The "organization" label catches all orgs (companies, non-profits, government,
    # schools) — redacted by policy.
    model = _load_gliner(model_id)
    out: list[Entity] = []
    for p in model.predict_entities(text, _GLINER_LABELS, threshold=0.5):
        typ = _LABEL_MAP.get(str(p.get("label", "")).upper())
        if typ:
            out.append(Entity(typ, int(p["start"]), int(p["end"]), float(p.get("score", 0.85)), "gliner"))
    return out


def _span_marker_spans(model_id: str, text: str) -> list[Entity]:
    model = _load_span_marker(model_id)
    out: list[Entity] = []
    for p in model.predict(text):
        typ = _LABEL_MAP.get(str(p.get("label", "")).upper())
        s, e = p.get("char_start_index"), p.get("char_end_index")
        if typ and s is not None and e is not None:
            out.append(Entity(typ, int(s), int(e), float(p.get("score", 0.9)), "span-marker-ner"))
    return out


def _spacy_spans(model_id: str, text: str) -> list[Entity]:
    nlp = _load_spacy(model_id)
    out: list[Entity] = []
    for ent in nlp(text).ents:
        typ = _LABEL_MAP.get(ent.label_.upper())
        if typ:
            out.append(Entity(typ, ent.start_char, ent.end_char, 0.85, "calamancy"))
    return out


def detect_name_entities(text: str, model_opt: dict) -> list[Entity]:
    """Union of name spans from the configured NER model(s). Raises NerUnavailable
    if the PRIMARY model can't load (recall-first: don't silently skip names).
    The secondary model is best-effort."""
    spans: list[Entity] = []
    primary = model_opt.get("ner_model")
    secondary = model_opt.get("ner_secondary")
    english = model_opt.get("ner_english")
    if primary:
        spans += _span_marker_spans(primary, text)
    if secondary:
        try:
            spans += _spacy_spans(secondary, text)
        except NerUnavailable:
            pass  # secondary is an optional booster
    if english:
        try:
            spans += _gliner_spans(english, text)
        except NerUnavailable:
            pass  # multilingual GLiNER booster optional; the primary model still governs the 503
    return spans
