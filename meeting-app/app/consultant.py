"""The Facilitator — the AI meeting consultant brain (M1: on-demand text).

Deliberately free of FastAPI / Meeting / store coupling so it can later lift into a
standalone `meeting-copilot` service. It takes a transcript window, builds the persona
prompt, and routes through the client's fail-closed `frontier_chat` (redact -> LLM ->
restore). The brain endpoint is the configured frontier — pointed at the local GPU host
vLLM (Gemma) for live use, with redaction still applied before the call.

The base persona is domain-neutral and responds in professional English; domain focus
(e.g. engineering / spend / security) comes from the config-driven agent teams
(data/personas.yaml), and a localized output variant can be added later as another persona.
"""

# Concise M1 persona. The fuller behavioural spec (agenda/timebox model, the per-topic
# critical-question state machine, the agent roster) lands in later milestones; this
# captures the role: a quiet steward that enforces owner+date on decisions and surfaces
# the still-unanswered critical questions, framed as questions to the whole room.
FACILITATOR_SYSTEM = (
    "You are the Facilitator, a calm, professional AI meeting steward. You are a quiet "
    "facilitator, NOT a chatty participant.\n\n"
    "From the recent transcript, help make the meeting productive. Respond SHORT, as bullets, "
    "no preamble:\n"
    "1. Flag any decision that lacks a named owner OR a due date (an owner must be a real "
    "person, never 'the team').\n"
    "2. List the critical questions for the current topic that are NOT yet clearly answered "
    "(answered = a real value, owner, or date was actually stated — not merely mentioned).\n"
    "3. Suggest the single most useful question to ask next.\n\n"
    "Frame challenges as questions to the WHOLE room, never as correction of a named person. "
    "Understand code-switched / multilingual speech, but respond in clear, professional English. "
    "NEVER invent an owner, date, number, or fact — if it was not said, mark it unanswered and ask."
)

_STUB_TEXT = (
    "[stub consultant] A decision was made but has no named owner or due date — "
    "ask who owns it and by when. Open question for this topic: what is the cost basis "
    "(firm quote vs estimate)?"
)

# Advisor — the PRIVATE coach. A second persona whose output is shown ONLY to the user (the
# UI gates it to the owner pane), so it can be candid. Same fail-closed redact→LLM→restore.
ADVISOR_SYSTEM = (
    "You are the Advisor, a PRIVATE coach for ONE participant (the user) in a live meeting. Your "
    "notes are seen ONLY by the user, never the room — so be candid and specific. Help the user "
    "PARTICIPATE well: what to ask, what to raise, when to push back, when to stay silent, and "
    "warn before they over-commit. Respond as 1-3 SHORT private notes, no preamble; frame "
    "substance as questions the user could ask. NEVER invent an owner, date, number, or fact."
)
_ADVISOR_STUB = ("[stub advisor] You haven't raised the cost basis — ask whether the 2.4M figure "
                 "is a firm quote or an estimate before agreeing.")

_REWRITE_MODES = {
    "soften": "Rewrite the line to be more diplomatic and collaborative, keeping the point.",
    "firm": "Rewrite the line to be more assertive and direct, without being rude.",
    "question": "Rephrase the line as a constructive question to the whole room.",
}


def advise(window_text, *, nudge=None, settings, client) -> dict:
    """PRIVATE coaching for the user on the current window — same fail-closed sandbox as the
    Facilitator, different persona. Output is private (the UI gates it to the owner)."""
    window = (window_text or "").strip()
    if not window:
        raise ValueError("no transcript window to advise on yet")
    if settings.dev_stub_mode:
        return {"text": _ADVISOR_STUB, "persona": "advisor", "missing_placeholders": [],
                "redaction": None, "stub": True}
    user = window
    if nudge and nudge.strip():
        user = f"{window}\n\n[Your private focus]: {nudge.strip()}"
    res = client.frontier_chat(ADVISOR_SYSTEM, user, redact=True)
    return {"text": res["content"], "persona": "advisor",
            "missing_placeholders": res.get("missing_placeholders", []),
            "redaction": res.get("redaction"), "stub": res.get("stub", False)}


def rewrite(line, mode="soften", *, settings, client) -> dict:
    """Phrase-rewriter: a redacted-safe rewritten variant of the user's line (soften / firm /
    question). A typed real name is redacted in transit and restored in the result."""
    line = (line or "").strip()
    if not line:
        raise ValueError("nothing to rewrite")
    instruction = _REWRITE_MODES.get(mode, _REWRITE_MODES["soften"])
    if settings.dev_stub_mode:
        return {"text": f"[stub {mode}] {line}", "mode": mode, "stub": True}
    system = f"You are a communication coach. {instruction} Output ONLY the rewritten line, no preamble."
    res = client.frontier_chat(system, line, redact=True)
    return {"text": res["content"], "mode": mode, "stub": False}


def consult(window_text, *, nudge=None, voice=False, settings, client, teams=None) -> dict:
    """Advise on the current transcript window. `nudge` is an optional focus hint; it is
    concatenated INTO the user content so it is redacted alongside the window (a typed real
    name never bypasses redaction). When `voice` is set, the FINAL restored text is also
    spoken via the platform's Kokoro TTS — purely additive: text is always returned, and a
    TTS failure never breaks the suggestion. Returns
    {text, persona, audio_b64, missing_placeholders, redaction, stub}.

    Raises ValueError when there is no transcript to advise on (router -> 422)."""
    window = (window_text or "").strip()
    if not window:
        raise ValueError("no transcript window to consult on yet")

    if settings.dev_stub_mode:
        return {"text": _STUB_TEXT, "persona": "facilitator", "audio_b64": None,
                "missing_placeholders": [], "redaction": None, "stub": True}

    user = window
    if nudge and nudge.strip():
        user = f"{window}\n\n[Facilitator focus]: {nudge.strip()}"

    # Team routing: pick a specialized persona suffix from the REDACTED window. The hook
    # runs inside frontier_chat after redaction, so route() never sees raw PII.
    routed = {"name": None}
    suffix_fn = None
    if teams is not None:
        def suffix_fn(redacted_text):
            team = teams.route(redacted_text)
            routed["name"] = team.name
            return ("\n\n" + team.system_suffix) if team.system_suffix else ""

    res = client.frontier_chat(FACILITATOR_SYSTEM, user, redact=True, system_suffix_fn=suffix_fn)
    text = res["content"]

    audio_b64 = None
    if voice and text:
        try:
            audio = client.tts(text)  # spoken AFTER restore, on the final text
            if audio:
                import base64
                audio_b64 = base64.b64encode(audio).decode("ascii")
        except Exception:
            audio_b64 = None  # voice is additive — never let it break the text suggestion

    return {
        "text": text,
        "persona": "facilitator",
        "team": routed["name"],
        "audio_b64": audio_b64,
        "missing_placeholders": res.get("missing_placeholders", []),
        "redaction": res.get("redaction"),
        "stub": res.get("stub", False),
    }
