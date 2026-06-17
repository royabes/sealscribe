"""The recorded-meeting pipeline populates the structured decisions/actions/risks from
the extraction step (best-effort: extraction failure never breaks the meeting)."""

from app.config import Settings
from app.pipeline import process_recorded_meeting
from app.platform_client import PlatformClient


def test_pipeline_populates_structured_records_with_ids():
    client = PlatformClient(Settings(dev_stub_mode=True))
    m, _ = process_recorded_meeting(b"audio", client, title="t")

    # stub extraction yields a decision + an action; the pipeline assigns ids + builds models
    assert m.decisions and m.decisions[0].id and m.decisions[0].text
    assert m.decisions[0].status == "open"
    assert m.actions and m.actions[0].id
    # transcript + minutes still produced as before
    assert m.transcript and m.minutes.summary
    # all generated ids are unique across the three registries
    ids = [r.id for r in (*m.decisions, *m.actions, *m.risks)]
    assert len(ids) == len(set(ids))


class _NoRecordsClient(PlatformClient):
    def extract_records(self, transcript, already_redacted=False):
        return {"decisions": [], "actions": [], "risks": []}  # extraction unavailable


def test_pipeline_survives_empty_extraction():
    m, _ = process_recorded_meeting(b"audio", _NoRecordsClient(Settings(dev_stub_mode=True)), title="t")
    assert m.decisions == [] and m.actions == [] and m.risks == []
    assert m.transcript and m.minutes.summary   # meeting still complete
