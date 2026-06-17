import re
from uuid import uuid4

from app.merge import merge
from app.minutes import parse_action_items
from app.platform_client import PlatformClient, PlatformError
from app.schemas import Action, Decision, Meeting, Minutes, Risk, SpeakerLine

# Section marker (control chars — never PII, survives redaction) to redact transcript +
# title + speaker labels in ONE pass and split them back out with a single mapping.
_SEP = "\n\x01\x01\n"
_SPEAKER_RE = re.compile(r"(SPEAKER_\d+|UNKNOWN)\Z", re.IGNORECASE)

# I3 post-redaction verifier: count capitalized multi-word sequences that survived redaction
# and look like a missed proper noun (the irreducible ~10% NER miss). Recall-first: over-flags
# by design — we FLAG that redaction may be incomplete, we do not hide it. Only the COUNT is
# persisted, never the candidate strings (those would be the leaked name).
_PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z_]*_\d+>")
_PROPER_NOUN_RE = re.compile(
    r"\b[A-Z][a-z]{1,}(?:\s+(?:de|del|dela|della|van|von|la|el)\b)?\s+[A-Z][a-z]{1,}\b"
)
_NOT_NAMES = {
    "Meeting Minutes", "Key Decisions", "Action Items", "Discussion Points", "Next Steps",
    "Risk Management", "Project Review", "Budget Status", "Go No",
}


def _residual_proper_nouns(text: str) -> int:
    if not text:
        return 0
    cleaned = _PLACEHOLDER_RE.sub(" ", text)
    return sum(1 for m in _PROPER_NOUN_RE.finditer(cleaned) if m.group() not in _NOT_NAMES)


def _redact_at_ingest(client, transcript, title, lines):
    """ONE redaction pass over transcript + title + real-name speaker labels → consistent
    placeholders sharing a single mapping. Returns (red_transcript, red_title, red_lines,
    mapping). FAIL-CLOSED: a down gateway raises PlatformError (caller → 502); a stubbed
    gateway (NER skipped) refuses rather than store un-redacted names."""
    real_labels = [s for s in dict.fromkeys(l["speaker"] for l in lines)
                   if s and not _SPEAKER_RE.match(s)]
    combined = (transcript or "") + _SEP + (title or "") + _SEP + "\n".join(real_labels)
    red = client.redact(combined, reversible=True, return_mapping=True)
    if red.get("stub") and not client.s.dev_stub_mode:
        raise PlatformError(
            "privacy-gateway is in stub mode (name NER skipped); refusing to store un-redacted names"
        )
    parts = red["redacted_text"].split(_SEP)
    red_transcript = parts[0] if parts else (transcript or "")
    red_title = (parts[1] if len(parts) > 1 else (title or "")) or None
    red_label_lines = parts[2].split("\n") if len(parts) > 2 and parts[2] else []
    label_map = dict(zip(real_labels, red_label_lines))
    mapping = red.get("mapping") or {}

    # Redact each diarized line's text too (it carries the same names as the transcript) by
    # applying the mapping's value→placeholder — same placeholders, no extra gateway call.
    value_to_ph = {v: k for k, v in mapping.items()}

    def _apply(text):
        for val, ph in value_to_ph.items():
            text = text.replace(val, ph)
        return text

    red_lines = [
        {**l, "speaker": label_map.get(l["speaker"], l["speaker"]), "text": _apply(l["text"])}
        for l in lines
    ]
    return red_transcript, red_title, red_lines, mapping


def _rid() -> str:
    return uuid4().hex[:8]


def _build_records(records: dict) -> tuple[list[Decision], list[Action], list[Risk]]:
    """Turn the extractor's loosely-typed dicts into validated, id'd records, skipping
    any entry without text (a real decision/action/risk must say something)."""
    decisions = [
        Decision(id=_rid(), text=d["text"].strip(), owner=d.get("owner"), due=d.get("due"),
                 done_criterion=d.get("done_criterion"), status=(d.get("status") or "open"))
        for d in records.get("decisions", []) if isinstance(d, dict) and (d.get("text") or "").strip()
    ]
    actions = [
        Action(id=_rid(), text=a["text"].strip(), owner=a.get("owner"), due=a.get("due"))
        for a in records.get("actions", []) if isinstance(a, dict) and (a.get("text") or "").strip()
    ]
    risks = [
        Risk(id=_rid(), text=r["text"].strip(), severity=r.get("severity"),
             owner=r.get("owner"), mitigation=r.get("mitigation"))
        for r in records.get("risks", []) if isinstance(r, dict) and (r.get("text") or "").strip()
    ]
    return decisions, actions, risks


def process_recorded_meeting(
    audio: bytes,
    client: PlatformClient,
    title: str | None = None,
    num_speakers: int | None = None,
) -> tuple[Meeting, dict | None]:
    """Transcribe → diarize → merge → (redact at ingest) → summarize → Meeting.

    REDACTED-AT-REST (real mode): one redaction pass at ingest turns transcript + title +
    speaker labels into placeholders; minutes + records are produced on the REDACTED text
    (no restore). The Meeting therefore holds only placeholders; the real values come back
    in the returned `mapping` (encrypted by the store) and are restored at read time.
    Fail-closed: redaction unavailable/stubbed fails the meeting. Stub mode keeps the old
    (no-redaction) path. Diarization still degrades gracefully. Returns (meeting, mapping).
    """
    tr = client.transcribe(audio)

    diarization_available = True
    try:
        di = client.diarize(audio, num_speakers=num_speakers)
    except PlatformError:
        di = {"segments": [], "num_speakers": 0}
        diarization_available = False

    lines = merge(tr.get("segments") or [], di.get("segments") or [])
    transcript_text = tr.get("text") or " ".join(line["text"] for line in lines)
    title_text = title

    mapping = None
    already = False
    if not client.s.dev_stub_mode:
        transcript_text, title_text, lines, mapping = _redact_at_ingest(
            client, transcript_text, title_text, lines
        )
        already = True

    summary = client.summarize(transcript_text, style="minutes", already_redacted=already)
    actions = client.summarize(transcript_text, style="actions", already_redacted=already)

    # Structured extraction (best-effort: degrades to empty, never fails the meeting).
    decisions, struct_actions, risks = _build_records(
        client.extract_records(transcript_text, already_redacted=already)
    )

    stub = bool(tr.get("stub") or di.get("stub") or summary.get("stub"))
    if diarization_available:
        speakers = di.get("num_speakers") or len({line["speaker"] for line in lines}) or 0
    else:
        speakers = 0

    minutes_summary = summary.get("summary", "")
    action_list = parse_action_items(actions.get("summary", ""))

    # I3 verifier: did any proper noun survive the redaction (NER miss)? Persist a flag + count
    # (never the candidate names). Only meaningful on the redacted (real-mode) path.
    redaction_meta = summary.get("redaction")
    if already:
        verify_text = " ".join([
            transcript_text, title_text or "", minutes_summary, *action_list,
            *[d.text or "" for d in decisions], *[d.owner or "" for d in decisions],
            *[a.text or "" for a in struct_actions], *[a.owner or "" for a in struct_actions],
            *[r.text or "" for r in risks], *[ln["speaker"] for ln in lines],
        ])
        residual = _residual_proper_nouns(verify_text)
        redaction_meta = {"applied": True, "entity_count": len(mapping or {}),
                          "unverified": residual > 0, "residual_count": residual}

    meeting = Meeting(
        id=uuid4().hex[:12],
        title=title_text,
        transcript=transcript_text,
        lines=[SpeakerLine(**line) for line in lines],
        num_speakers=speakers,
        minutes=Minutes(summary=minutes_summary, action_items=action_list),
        stub=stub,
        diarization_available=diarization_available,
        redaction=redaction_meta,
        decisions=decisions,
        actions=struct_actions,
        risks=risks,
    )
    return meeting, mapping
