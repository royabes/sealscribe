"""Deterministic PII recognizers (pure regex + structural validation).

The high-confidence, language-agnostic floor of the redactor — always available,
no ML deps. We validate only STRUCTURALLY (format/length) and reject obvious junk;
we do NOT guess unpublished ID checksums, because a wrong checksum would reject
real IDs (a false negative = a leak). Over-matching (false positives) is acceptable
under the over-redaction bias. Checksum precision is a later refinement.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Entity:
    type: str
    start: int
    end: int
    score: float
    recognizer: str
    group: str = ""   # alias-collapse key (empty → key by surface value; back-compat)


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _not_junk(s: str) -> bool:
    """Reject all-same-digit runs (0000…, 1111…) — not real identifiers."""
    d = _digits(s)
    return len(set(d)) > 1


def _luhn_ok(s: str) -> bool:
    d = _digits(s)
    if len(d) < 13 or len(d) > 19:
        return False
    return _luhn_n(d, len(d))


def _luhn_n(s: str, n: int) -> bool:
    """Luhn (mod-10) over exactly `n` digits."""
    d = _digits(s)
    if len(d) != n:
        return False
    total, alt = 0, False
    for ch in reversed(d):
        x = int(ch)
        if alt:
            x *= 2
            if x > 9:
                x -= 9
        total += x
        alt = not alt
    return total % 10 == 0


def _luhn9(s: str) -> bool:    # Canadian SIN
    return _luhn_n(s, 9)


def _luhn10(s: str) -> bool:   # Ontario OHIP health number
    return _luhn_n(s, 10)


def _bc_phn_mod11(s: str) -> bool:   # BC Personal Health Number (leading 9 + mod-11)
    d = _digits(s)
    if len(d) != 10 or d[0] != "9":
        return False
    weights = (2, 4, 8, 5, 10, 9, 7, 3)          # digits 2..9 (between lead-9 and check)
    total = sum(int(c) * w for c, w in zip(d[1:9], weights))
    check = 11 - (total % 11)
    if check in (10, 11):                         # documented invalid
        return False
    return check == int(d[9])


# (type, compiled regex, score, validator|None). Patterns use digit-boundary
# lookarounds so they don't fire inside longer numbers. Order matters only for
# readability — overlaps are resolved later in pseudonymize.resolve_overlaps.
_NB = r"(?<![\d-])"   # left: not preceded by a digit or dash
_NA = r"(?![\d-])"    # right: not followed by a digit or dash
_NBX = r"(?<![A-Z0-9])"   # alphanumeric-ID boundaries (passports, licences)
_NAX = r"(?![A-Z0-9])"

_SPECS = [
    ("EMAIL_ADDRESS", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), 1.0, None),
    ("CREDIT_CARD", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?<=\d)"), 0.9, _luhn_ok),
    ("PH_MOBILE_NUMBER", re.compile(rf"{_NB}(?:\+63|0)[\s-]?(?:9\d{{2}}|8[5-9]\d)[\s-]?\d{{3}}[\s-]?\d{{4}}{_NA}"), 0.9, _not_junk),
    ("PH_LANDLINE", re.compile(rf"{_NB}(?:\+63|0)[\s-]?2[\s-]?\d{{4}}[\s-]?\d{{4}}{_NA}"), 0.6, _not_junk),
    ("PH_SSS", re.compile(rf"{_NB}\d{{2}}-\d{{7}}-\d{_NA}"), 0.85, _not_junk),
    ("PH_PHILHEALTH", re.compile(rf"{_NB}\d{{2}}-\d{{9}}-\d{_NA}"), 0.85, _not_junk),
    ("PH_TIN", re.compile(rf"{_NB}\d{{3}}-\d{{3}}-\d{{3}}(?:-\d{{2,5}})?{_NA}"), 0.85, _not_junk),
    ("PH_PHILSYS", re.compile(rf"{_NB}\d{{4}}-?\d{{4}}-?\d{{4}}{_NA}"), 0.8, _not_junk),
    ("PH_UMID_CRN", re.compile(rf"{_NB}\d{{4}}-\d{{7}}-\d{_NA}"), 0.8, _not_junk),
    ("PH_DRIVERS_LICENSE", re.compile(rf"{_NB}[A-Z]\d{{2}}-?\d{{2}}-?\d{{6}}{_NA}"), 0.8, _not_junk),
    ("PH_PASSPORT", re.compile(rf"{_NB}[A-Z]{{1,2}}\d{{7}}[A-Z]?{_NA}"), 0.6, None),
    # --- North American (Canada primary, US secondary). Checksums are BOOSTERS via
    # the two-recognizer pattern (high-score checksum-confirmed + low-score structural
    # fallback) — never a rejecting validator (a checksum reject would leak a garbled ID).
    ("CA_SIN", re.compile(rf"{_NB}\d{{3}}[ -]?\d{{3}}[ -]?\d{{3}}{_NA}"), 0.85, lambda s: _not_junk(s) and _luhn9(s)),
    ("CA_SIN", re.compile(rf"{_NB}\d{{3}}[ -]?\d{{3}}[ -]?\d{{3}}{_NA}"), 0.60, _not_junk),
    ("CA_POSTAL_CODE", re.compile(r"(?i)\b(?![DFIOQUWZ])[A-Z]\d(?![DFIOQU])[A-Z][ -]?\d(?![DFIOQU])[A-Z]\d\b"), 0.45, None),
    ("NANP_PHONE", re.compile(rf"{_NB}(?:\+?1[ .\-]?)?\(?[2-9]\d{{2}}\)?[ .\-]?[2-9]\d{{2}}[ .\-]?\d{{4}}{_NA}"), 0.8, _not_junk),
    ("CA_HEALTH_OHIP", re.compile(rf"{_NB}\d{{4}}[ -]?\d{{3}}[ -]?\d{{3}}(?:[ -]?[A-Z]{{1,2}})?(?![\dA-Za-z])"), 0.85, lambda s: _not_junk(s) and _luhn10(s)),
    ("CA_HEALTH_OHIP", re.compile(rf"{_NB}\d{{4}}[ -]?\d{{3}}[ -]?\d{{3}}(?:[ -]?[A-Z]{{1,2}})?(?![\dA-Za-z])"), 0.55, _not_junk),
    ("CA_HEALTH_BC_PHN", re.compile(rf"{_NB}9\d{{3}}[ -]?\d{{3}}[ -]?\d{{3}}{_NA}"), 0.9, lambda s: _not_junk(s) and _bc_phn_mod11(s)),
    ("CA_HEALTH_BC_PHN", re.compile(rf"{_NB}9\d{{3}}[ -]?\d{{3}}[ -]?\d{{3}}{_NA}"), 0.6, _not_junk),
    ("CA_HEALTH_QC_RAMQ", re.compile(r"(?i)\b[A-Z]{4}[ -]?\d{4}[ -]?\d{4}\b"), 0.6, _not_junk),
    ("CA_NUMERIC_ID_9", re.compile(rf"{_NB}\d{{3}}[ -]?\d{{3}}[ -]?\d{{3}}{_NA}"), 0.55, _not_junk),
    ("CA_DRIVERS_LICENCE_ON", re.compile(r"(?i)\b[A-Z]\d{4}[ -]?\d{5}[ -]?\d{5}\b"), 0.7, None),
    ("CA_PASSPORT", re.compile(rf"{_NBX}(?:[A-Z]{{2}}\d{{6}}|[A-Z]\d{{6}}[A-Z]{{2}}){_NAX}"), 0.55, None),
    ("US_ITIN", re.compile(rf"{_NB}9\d{{2}}[ -]?(?:5[0-9]|6[0-5]|7\d|8[0-8]|9[0-24-9])[ -]?\d{{4}}{_NA}"), 0.8, _not_junk),
    ("US_SSN", re.compile(rf"{_NB}(?!000|666|9\d\d)\d{{3}}[ -]?(?!00)\d{{2}}[ -]?(?!0000)\d{{4}}{_NA}"), 0.75, _not_junk),
    ("US_ZIP", re.compile(rf"{_NB}\d{{5}}(?:[ -]\d{{4}})?{_NA}"), 0.4, _not_junk),
]


def detect_pattern_entities(text: str, score_threshold: float = 0.0) -> list[Entity]:
    """All deterministic PII spans in `text` (may overlap; resolved downstream)."""
    out: list[Entity] = []
    for typ, rx, score, validator in _SPECS:
        if score < score_threshold:
            continue
        for m in rx.finditer(text):
            span = m.group(0)
            if validator and not validator(span):
                continue
            out.append(Entity(typ, m.start(), m.end(), score, typ.lower()))
    return out
