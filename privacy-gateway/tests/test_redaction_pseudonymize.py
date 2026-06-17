"""Reversible pseudonymization: detect spans -> consistent <TYPE_N> placeholders
-> restore byte-for-byte. Pure Python; the leak-safety + round-trip guarantees
live here (must stay green in CI)."""

from app.redaction.pseudonymize import redact, resolve_overlaps, restore
from app.redaction.recognizers import Entity


def _ents(*tuples):
    return [Entity(t, s, e, sc, "test") for (t, s, e, sc) in tuples]


def test_redacts_and_round_trips_exactly():
    text = "Si Maria, TIN 123-456-789-000, email maria@x.com."
    ents = _ents(("PERSON", 3, 8, 0.93), ("PH_TIN", 14, 29, 1.0), ("EMAIL_ADDRESS", 37, 48, 1.0))
    r = redact(text, ents, reversible=True)
    assert "<PERSON_1>" in r["redacted_text"]
    assert "<PH_TIN_1>" in r["redacted_text"]
    assert "Maria" not in r["redacted_text"] and "123-456-789-000" not in r["redacted_text"]
    back, missing = restore(r["redacted_text"], r["mapping"])
    assert back == text
    assert missing == []


def test_same_value_gets_same_placeholder():
    text = "Maria called. Then Maria left. Bob stayed."
    ents = _ents(("PERSON", 0, 5, 0.9), ("PERSON", 19, 24, 0.9), ("PERSON", 31, 34, 0.9))
    r = redact(text, ents, reversible=True)
    # two Marias share one placeholder; Bob is distinct
    assert r["redacted_text"].count("<PERSON_1>") == 2
    assert "<PERSON_2>" in r["redacted_text"]


def test_overlap_resolution_keeps_highest_score_then_longest():
    # a 12-digit number flagged as both PHILSYS (whole) and a shorter weaker match
    ents = _ents(("PH_PHILSYS", 0, 14, 0.85), ("PH_TIN", 0, 11, 0.4))
    resolved = resolve_overlaps(ents)
    assert len(resolved) == 1 and resolved[0].type == "PH_PHILSYS"


def test_restore_is_longest_placeholder_first():
    # <PERSON_1> must not corrupt <PERSON_10>
    mapping = {"<PERSON_1>": "Ana", "<PERSON_10>": "Ben"}
    text = "<PERSON_10> met <PERSON_1>."
    back, missing = restore(text, mapping)
    assert back == "Ben met Ana."
    assert missing == []


def test_missing_placeholder_reported_not_silently_wrong():
    # the frontier LLM dropped/renamed <PERSON_2> -> restore must flag it, not fake it
    mapping = {"<PERSON_1>": "Ana", "<PERSON_2>": "Ben"}
    text = "<PERSON_1> talked to Person Two."
    back, missing = restore(text, mapping)
    assert back == "Ana talked to Person Two."
    assert missing == ["<PERSON_2>"]


def test_irreversible_mode_has_no_mapping():
    text = "Maria here"
    r = redact(text, _ents(("PERSON", 0, 5, 0.9)), reversible=False)
    assert r["mapping"] == {}
    assert "Maria" not in r["redacted_text"]


def test_grouped_aliases_collapse_to_one_placeholder():
    # two surface forms of one company (alias-collapse via the group key) → one token
    text = "Initech and Initech Inc merged"
    ents = [
        Entity("COMPANY", 0, 7, 1.0, "custom", group="COMPANY:INI"),
        Entity("COMPANY", 12, 23, 1.0, "custom", group="COMPANY:INI"),
    ]
    r = redact(text, ents, reversible=True)
    assert r["redacted_text"].count("<COMPANY_1>") == 2
    assert "<COMPANY_2>" not in r["redacted_text"]
