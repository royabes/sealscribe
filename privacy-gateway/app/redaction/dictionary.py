"""User-editable custom-entity dictionary (deny-list) matcher.

Client-owned policy (domain-specific COMPANY/PROJECT names, internal codenames) is
passed per /v1/redact request as custom_terms and applied here as a stateless recognizer.
Emits Entity objects that flow into the existing resolve_overlaps()→redact()→
restore() path, so matches become reversible <COMPANY_1>/<PROJECT_1> placeholders.

Default matcher = a zero-dependency single regex alternation per (case-sensitivity)
bucket, mirroring Presidio's deny_list_to_regex: re.escape + \\W lookarounds (NOT
\\b, so dotted acronyms / ampersands / colons like "C.N.R.L." or "C&C Energy" match),
IGNORECASE. An optional flashtext2 fast path engages past a term-count threshold; it
is OFF unless flashtext2 is installed, keeping the CI core pure-Python.
"""

import re
from dataclasses import dataclass

from app.redaction.recognizers import Entity

_FLASHTEXT_THRESHOLD = 500  # tunable; benchmark on representative transcripts


@dataclass(frozen=True)
class CustomTerm:
    canonical: str
    type: str = "CUSTOM"
    aliases: tuple[str, ...] = ()
    match_mode: str = "phrase"      # "exact" | "phrase" (v1); "context"/"regex" reserved
    case_sensitive: bool = False
    enabled: bool = True
    score: float = 1.0
    group: str = ""                 # alias-collapse key (defaults to type:canonical)

    def surfaces(self) -> list[str]:
        return [self.canonical, *self.aliases]

    def group_id(self) -> str:
        return self.group or f"{self.type}:{self.canonical}"


def _clean(terms: list[CustomTerm]) -> list[CustomTerm]:
    out = []
    for t in terms:
        if not t.enabled:
            continue
        if not (t.canonical and t.canonical.strip()):
            continue
        if not re.search(r"\w", t.canonical):   # pure punctuation / whitespace
            continue
        out.append(t)
    return out


def _regex_for(surfaces: list[str], case_sensitive: bool) -> re.Pattern:
    # Presidio deny_list_to_regex: re.escape + \W lookarounds (NOT \b) + alternation,
    # longest surface first so the fullest match wins.
    escaped = [re.escape(s) for s in sorted(set(surfaces), key=len, reverse=True)]
    pattern = r"(?:^|(?<=\W))(" + "|".join(escaped) + r")(?:(?=\W)|$)"
    flags = re.DOTALL | re.MULTILINE | (0 if case_sensitive else re.IGNORECASE)
    return re.compile(pattern, flags)


def _detect_regex(text: str, terms: list[CustomTerm]) -> list[Entity]:
    out: list[Entity] = []
    for t in terms:
        rx = _regex_for(t.surfaces(), t.case_sensitive)
        gid = t.group_id()
        for m in rx.finditer(text):
            out.append(Entity(t.type, m.start(1), m.end(1), t.score, "dictionary", group=gid))
    return out


def _detect_flashtext(text: str, terms: list[CustomTerm]) -> list[Entity]:
    from flashtext2 import KeywordProcessor   # optional; word-level, original offsets

    out: list[Entity] = []
    buckets: dict[bool, tuple] = {}
    for t in terms:
        kp, meta = buckets.setdefault(
            t.case_sensitive, (KeywordProcessor(case_sensitive=t.case_sensitive), {})
        )
        for s in t.surfaces():
            kp.add_keyword(s)
            meta[s if t.case_sensitive else s.casefold()] = (t.type, t.score, t.group_id())
    for cs, (kp, meta) in buckets.items():
        for kw, start, end in kp.extract_keywords_with_span(text):
            typ, score, gid = meta[kw if cs else kw.casefold()]
            out.append(Entity(typ, start, end, score, "dictionary", group=gid))
    return out


def detect_custom_entities(text: str, terms: list[CustomTerm]) -> list[Entity]:
    """All custom-dictionary spans in `text` (may overlap; resolved downstream)."""
    terms = _clean(terms)
    if not terms:
        return []
    if sum(len(t.surfaces()) for t in terms) >= _FLASHTEXT_THRESHOLD:
        try:
            return _detect_flashtext(text, terms)
        except ImportError:
            pass  # fall back to the zero-dep regex path (CI core stays pure-Python)
    return _detect_regex(text, terms)
