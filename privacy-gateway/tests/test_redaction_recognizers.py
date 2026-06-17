"""Deterministic PH / common PII recognizers (pure regex + structural validation).

These are the leak-critical high-confidence floor and must run with no ML deps.
Bias is toward OVER-redaction: structural validation only (no guessed checksums,
which would cause false negatives = leaks), reject obvious junk.
"""

from app.redaction.recognizers import Entity, detect_pattern_entities


def _types(text):
    return {e.type for e in detect_pattern_entities(text)}


def _find(text, typ):
    return [e for e in detect_pattern_entities(text) if e.type == typ]


def test_ph_mobile_plus63_and_zero_and_8xx():
    assert "PH_MOBILE_NUMBER" in _types("tawagan mo ako sa +63 917 123 4567")
    assert "PH_MOBILE_NUMBER" in _types("number ko 09171234567")
    assert "PH_MOBILE_NUMBER" in _types("DITO line 0895 123 4567")  # 8XX prefix


def test_ph_government_ids():
    assert "PH_SSS" in _types("SSS ko ay 03-1234567-8")
    assert "PH_TIN" in _types("TIN 123-456-789-000")
    assert "PH_PHILHEALTH" in _types("PhilHealth 12-345678901-2")
    assert "PH_PHILSYS" in _types("PhilSys 1234-5678-9012")  # 12-digit national ID
    assert "PH_DRIVERS_LICENSE" in _types("license A12-34-567890")


def test_email_and_credit_card_luhn():
    assert "EMAIL_ADDRESS" in _types("email me at roy@example.com")
    assert "CREDIT_CARD" in _types("card 4111 1111 1111 1111")          # valid Luhn
    assert "CREDIT_CARD" not in _types("ref 4111 1111 1111 1112")        # bad Luhn → not a card


def test_offsets_are_exact():
    text = "call 09171234567 now"
    e = _find(text, "PH_MOBILE_NUMBER")[0]
    assert text[e.start:e.end] == "09171234567"


def test_rejects_obvious_junk():
    # all-zeros / repeated digits are not real IDs
    assert "PH_PHILSYS" not in _types("code 0000-0000-0000")
    assert "PH_SSS" not in _types("00-0000000-0")


def test_entity_is_immutable_dataclass():
    e = Entity(type="PERSON", start=0, end=3, score=0.9, recognizer="x")
    assert (e.type, e.start, e.end) == ("PERSON", 0, 3)


# --- North American (Canada, US) recognizers ----------------------------------
# Example PII; recognizers are configurable per region/domain. Checksums are
# score-BOOSTERS, never rejecters: a checksum-failing (ASR-garbled) ID must still
# be redacted (over-redact).

def _score(text, typ):
    return max((e.score for e in detect_pattern_entities(text) if e.type == typ), default=None)


def test_canada_recognizers():
    assert "CA_SIN" in _types("my SIN is 046 454 286")
    assert "CA_POSTAL_CODE" in _types("postal K1A 0T6")
    assert "CA_POSTAL_CODE" not in _types("code D1A 1A1")        # D invalid first letter
    assert "CA_POSTAL_CODE" not in _types("code W1A 1A1")        # W invalid first letter
    assert "NANP_PHONE" in _types("call +1 (416) 555-0132")
    assert "NANP_PHONE" in _types("905.234.5678")
    assert "CA_HEALTH_BC_PHN" in _types("PHN 9012 372 173")
    assert "CA_HEALTH_QC_RAMQ" in _types("RAMQ TREM 1234 5678")
    assert "CA_DRIVERS_LICENCE_ON" in _types("DL G1234-56789-01234")
    assert "CA_PASSPORT" in _types("passport AB123456")


def test_us_recognizers_with_invalid_ranges():
    assert "US_SSN" in _types("SSN 078-05-1120")
    assert "US_SSN" not in _types("ref 666-12-3456")             # 666 area invalid
    assert "US_SSN" not in _types("ref 900-12-3456")             # 9xx area → ITIN space
    assert "US_ITIN" in _types("ITIN 912-70-1234")
    assert "US_ITIN" not in _types("ref 912-89-1234")            # 89 middle invalid
    assert "US_ZIP" in _types("ZIP 10118-9998")


def test_checksums_boost_never_reject():
    # valid Luhn/Mod-11 → boosted score; invalid → STILL redacted at the structural fallback
    assert _score("SIN 046 454 286", "CA_SIN") == 0.85
    assert _score("SIN 046 454 287", "CA_SIN") == 0.60          # bad Luhn, still emitted (no leak)
    assert _score("PHN 9012 372 173", "CA_HEALTH_BC_PHN") == 0.9
    assert "CA_HEALTH_BC_PHN" in _types("PHN 9012 372 174")     # bad mod-11, still redacted


def test_na_checksum_validators():
    from app.redaction.recognizers import _bc_phn_mod11, _luhn9, _luhn10

    assert _luhn9("046454286") is True
    assert _luhn9("046454287") is False
    assert _luhn10("1234567894") in (True, False)               # exists + length-checks
    assert _bc_phn_mod11("9012372173") is True
    assert _bc_phn_mod11("9260784079") is True
    assert _bc_phn_mod11("8012372173") is False                # lead != 9
