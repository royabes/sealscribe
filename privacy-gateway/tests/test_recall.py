"""Recall gate — a missed PII is a LEAK, so recall (not precision) is the bar.

CI portion (pure Python): structured IDs + the user dictionary must have TOTAL recall
on well-formed inputs. Name (NER) recall is validated on-box against the live service
(opt-in) — set PRIVACY_RECALL_LIVE=<base_url> (+ PRIVACY_RECALL_KEY).
"""

import json
import os
from pathlib import Path

import pytest

from app.redaction.dictionary import CustomTerm, detect_custom_entities
from app.redaction.recognizers import detect_pattern_entities

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "pii_eval.json").read_text())


def _detect_deterministic(fx) -> list:
    text = fx["text"]
    ents = list(detect_pattern_entities(text))
    for c in fx.get("custom_terms", []) or []:
        ents += detect_custom_entities(text, [CustomTerm(
            canonical=c["canonical"], type=c.get("type", "CUSTOM"),
            aliases=tuple(c.get("aliases", ())), match_mode=c.get("match_mode", "phrase"),
            case_sensitive=c.get("case_sensitive", False),
        )])
    return ents


def _caught(text, gold, ents) -> bool:
    pos = text.find(gold["surface"])
    if pos < 0:
        return False
    s, e = pos, pos + len(gold["surface"])
    return any(en.type == gold["type"] and not (en.end <= s or en.start >= e) for en in ents)


def test_structured_and_dictionary_recall_is_total():
    """Regex IDs + dictionary (companies/projects) must miss NOTHING well-formed."""
    misses = []
    for fx in FIXTURES:
        ents = _detect_deterministic(fx)
        for g in fx["gold"]:
            if g["type"] == "PERSON":
                continue  # NER → validated on-box
            if not _caught(fx["text"], g, ents):
                misses.append((g["type"], g["surface"]))
    assert not misses, f"recall miss (= a leak): {misses}"


@pytest.mark.skipif(
    not os.environ.get("PRIVACY_RECALL_LIVE"),
    reason="set PRIVACY_RECALL_LIVE=<base_url> (+ PRIVACY_RECALL_KEY) to run the on-box name-recall gate",
)
def test_person_recall_live():
    """Name (NER) recall against the live service — PERSON ≥ 0.90 (a leaked name fails)."""
    import httpx

    base = os.environ["PRIVACY_RECALL_LIVE"].rstrip("/")
    key = os.environ.get("PRIVACY_RECALL_KEY", "")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    total = misses = 0
    leaked = []
    for fx in FIXTURES:
        persons = [g for g in fx["gold"] if g["type"] == "PERSON"]
        if not persons:
            continue
        body = {"text": fx["text"]}
        if fx.get("custom_terms"):
            body["custom_terms"] = fx["custom_terms"]
        red = httpx.post(f"{base}/v1/redact", headers=headers, json=body, timeout=120).json()["redacted_text"]
        for g in persons:
            total += 1
            if g["surface"] in red:  # name still present → not redacted → a leak
                misses += 1
                leaked.append(g["surface"])
    recall = (total - misses) / total if total else 1.0
    assert recall >= 0.90, f"PERSON recall {recall:.2f} < 0.90 — leaked: {leaked}"
