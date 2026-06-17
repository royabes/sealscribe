from pydantic import BaseModel


class SpeakerLine(BaseModel):
    speaker: str
    start: float
    end: float
    text: str


class Minutes(BaseModel):
    summary: str
    action_items: list[str] = []


# --- structured records (the foundation for registries / RAG / the knowledge graph) ---
# Identity is carried as group/canonical KEYS (placeholder-safe), with an optional `display`
# restored on-box at render time — so these records are redacted-at-rest.


class EntityRef(BaseModel):
    key: str                      # stable group/canonical key, e.g. "PERSON:maria-santos"
    label: str                    # PERSON / COMPANY / PROJECT / ...
    display: str | None = None    # restored name for rendering (not for a shared store)


class Decision(BaseModel):
    id: str
    text: str                          # the decision, one testable sentence
    owner: str | None = None           # owner key (a real person, never "the team")
    due: str | None = None             # ISO date or free text
    done_criterion: str | None = None
    supersedes: str | None = None      # id of a prior decision this replaces (decision lineage)
    status: str = "open"               # open / decided / deferred
    evidence_line: int | None = None   # index into lines[] (transcript anchor)


class Action(BaseModel):
    id: str
    text: str
    owner: str | None = None
    due: str | None = None
    status: str = "open"               # open / done
    evidence_line: int | None = None


class Risk(BaseModel):
    id: str
    text: str
    severity: str | None = None        # low / medium / high
    owner: str | None = None
    mitigation: str | None = None
    evidence_line: int | None = None


class Meeting(BaseModel):
    id: str
    title: str | None = None
    transcript: str
    lines: list[SpeakerLine]
    num_speakers: int
    minutes: Minutes
    stub: bool = False
    diarization_available: bool = True  # False → lines are UNKNOWN (platform diarization was down)
    # When the frontier summarizer ran, what was redacted before the text left the box.
    redaction: dict | None = None       # {applied, entity_count, types[]} or None
    # Structured records (default empty; populated by the extraction step). The cross-meeting
    # registries + knowledge graph are built from these.
    decisions: list[Decision] = []
    actions: list[Action] = []          # structured; minutes.action_items kept for back-compat
    risks: list[Risk] = []
    entities: list[EntityRef] = []      # group-keyed entities seen in the meeting
