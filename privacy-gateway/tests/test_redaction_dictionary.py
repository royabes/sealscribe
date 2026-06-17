"""User-editable custom-entity dictionary matcher (deny-list).

Client-owned terms (domain-specific COMPANY/PROJECT names, codenames) are matched
whole-word and flow into the same reversible-pseudonymization path. Pure Python,
CI-tested. The matcher mirrors Presidio's deny_list_to_regex (re.escape + \\W
lookarounds, NOT \\b) so dotted acronyms / ampersands match but inside-word
substrings don't.
"""

from app.redaction.dictionary import CustomTerm, detect_custom_entities


def _surfaces(text, terms):
    return {text[e.start:e.end] for e in detect_custom_entities(text, terms)}


def test_whole_word_not_inside_word():
    terms = [CustomTerm(canonical="Shell", type="COMPANY", match_mode="exact")]
    assert "Shell" in _surfaces("Shell shares rose today", terms)
    assert detect_custom_entities("shellfish stew", terms) == []   # no inside-word match


def test_dotted_acronym_and_ampersand_and_hyphen():
    terms = [
        CustomTerm(canonical="A.C.M.E.", type="COMPANY"),
        CustomTerm(canonical="B&B Logistics", type="COMPANY"),
        CustomTerm(canonical="Smith-Jones", type="COMPANY"),
    ]
    assert "A.C.M.E." in _surfaces("we met A.C.M.E. today", terms)
    assert "B&B Logistics" in _surfaces("at B&B Logistics site", terms)
    assert "Smith-Jones" in _surfaces("hired Smith-Jones for it", terms)


def test_multiword_phrase_case_insensitive():
    terms = [CustomTerm(canonical="Project Atlas", type="PROJECT")]
    out = detect_custom_entities("we reviewed project atlas timeline", terms)
    assert out and out[0].type == "PROJECT"
    assert out[0].score == 1.0


def test_aliases_collapse_to_one_group():
    terms = [CustomTerm(canonical="Initech Corporation", type="COMPANY",
                        aliases=("Initech", "Initech Inc"))]
    out = detect_custom_entities("Initech and Initech Inc are the same", terms)
    assert len({e.group for e in out}) == 1            # one alias-collapse group
    assert all(e.type == "COMPANY" for e in out)


def test_disabled_and_junk_ignored():
    assert detect_custom_entities("Shell here", [CustomTerm(canonical="Shell", enabled=False)]) == []
    assert detect_custom_entities("x", [CustomTerm(canonical="   ", type="COMPANY")]) == []
    assert detect_custom_entities("x", [CustomTerm(canonical="--", type="COMPANY")]) == []
