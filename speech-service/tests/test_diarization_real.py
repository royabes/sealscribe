"""Unit tests for the real (non-stub) pyannote diarization backend and the
STT + diarization merge utility.

pyannote.audio runs in-process (not over HTTP) and needs torch + a gated HF
model, so we monkeypatch the pipeline *loader* — no GPU / model download in CI.
The live path is exercised only on a host where pyannote is installed.
"""

import pytest

from app import services
from app.config import Settings

PYANNOTE_OPT = {
    "name": "pyannote-community-1",
    "backend": "pyannote",
    "model_id": "pyannote/speaker-diarization-community-1",
}


def _real_settings(**over):
    base = dict(dev_stub_mode=False, require_auth=False, pyannote_hf_token="hf_test")
    base.update(over)
    return Settings(**base)


class _FakeTurn:
    def __init__(self, start, end):
        self.start = start
        self.end = end


class _FakeAnnotation:
    """Mimics a pyannote Annotation's itertracks(yield_label=True)."""

    def __init__(self, tracks):  # tracks: list[(_FakeTurn, label)]
        self._tracks = tracks

    def itertracks(self, yield_label=False):
        for turn, label in self._tracks:
            yield (turn, None, label) if yield_label else (turn, None)


def _fake_loader(annotation, captured=None):
    """Return a loader that yields a pipeline callable returning `annotation`."""

    def loader(model_id, token):
        def pipeline(path, **kwargs):
            if captured is not None:
                captured["path"] = path
                captured["kwargs"] = kwargs
            return annotation
        return pipeline

    return loader


class _FakeDiarizeOutput:
    """Mimics pyannote 4.x DiarizeOutput, which wraps the Annotation."""

    def __init__(self, annotation):
        self.speaker_diarization = annotation


# --- pyannote backend ---------------------------------------------------------

async def test_pyannote_diarization_success(monkeypatch):
    ann = _FakeAnnotation(
        [(_FakeTurn(0.0, 2.5), "SPEAKER_00"), (_FakeTurn(2.5, 5.0), "SPEAKER_01")]
    )
    monkeypatch.setattr(services, "_load_pyannote_pipeline", _fake_loader(ann), raising=False)

    result = await services.diarize(b"RIFFwav", dict(PYANNOTE_OPT), None, _real_settings())

    assert result["stub"] is False
    assert result["model"] == "pyannote-community-1"
    assert [s["speaker"] for s in result["segments"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert (result["segments"][0]["start"], result["segments"][0]["end"]) == (0.0, 2.5)
    assert result["segments"][0]["text"] is None
    assert result["num_speakers"] == 2  # inferred from distinct speakers


async def test_pyannote_diarization_4x_diarizeoutput(monkeypatch):
    """pyannote 4.x returns a DiarizeOutput (.speaker_diarization) rather than an
    Annotation; we must unwrap it."""
    ann = _FakeAnnotation(
        [(_FakeTurn(0.0, 2.0), "SPEAKER_00"), (_FakeTurn(2.0, 4.0), "SPEAKER_01")]
    )

    def loader(model_id, token):
        def pipeline(path, **kwargs):
            return _FakeDiarizeOutput(ann)

        return pipeline

    monkeypatch.setattr(services, "_load_pyannote_pipeline", loader, raising=False)
    result = await services.diarize(b"x", dict(PYANNOTE_OPT), None, _real_settings())
    assert [s["speaker"] for s in result["segments"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert result["num_speakers"] == 2
    assert result["stub"] is False


async def test_pyannote_passes_num_speakers_hint(monkeypatch):
    captured = {}
    ann = _FakeAnnotation([(_FakeTurn(0.0, 1.0), "SPEAKER_00")])
    monkeypatch.setattr(
        services, "_load_pyannote_pipeline", _fake_loader(ann, captured), raising=False
    )

    await services.diarize(b"x", dict(PYANNOTE_OPT), 3, _real_settings())
    assert captured["kwargs"].get("num_speakers") == 3


async def test_pyannote_passes_min_max_speaker_bounds(monkeypatch):
    """Callers can bound the auto-detected speaker count without forcing an exact
    number (pyannote accepts min_speakers/max_speakers)."""
    captured = {}
    ann = _FakeAnnotation([(_FakeTurn(0.0, 1.0), "SPEAKER_00")])
    monkeypatch.setattr(
        services, "_load_pyannote_pipeline", _fake_loader(ann, captured), raising=False
    )

    await services.diarize(
        b"x", dict(PYANNOTE_OPT), None, _real_settings(), min_speakers=2, max_speakers=5
    )
    assert captured["kwargs"].get("min_speakers") == 2
    assert captured["kwargs"].get("max_speakers") == 5
    # No exact count given → must NOT pin num_speakers.
    assert "num_speakers" not in captured["kwargs"]


async def test_pyannote_requires_hf_token():
    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.diarize(b"x", dict(PYANNOTE_OPT), None, _real_settings(pyannote_hf_token=None))
    assert exc.value.status_code == 503
    assert "PYANNOTE_HF_TOKEN" in exc.value.detail


async def test_pyannote_backend_error_returns_503(monkeypatch):
    def boom_loader(model_id, token):
        def pipeline(path, **kwargs):
            raise RuntimeError("cuda oom")
        return pipeline

    monkeypatch.setattr(services, "_load_pyannote_pipeline", boom_loader, raising=False)

    with pytest.raises(services.BackendNotConfigured) as exc:
        await services.diarize(b"x", dict(PYANNOTE_OPT), None, _real_settings())
    assert exc.value.status_code == 503
    assert "unavailable" in exc.value.detail


async def test_pyannote_inference_is_serialized(monkeypatch):
    """One GPU, one stateful pipeline: concurrent diarize calls must NOT run the
    pipeline in parallel — _DIARIZE_LOCK serializes load+inference."""
    import asyncio
    import threading
    import time

    counter_lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def loader(model_id, token):
        def pipeline(path, **kwargs):
            with counter_lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)  # hold the "GPU" so overlap would be observable
            with counter_lock:
                state["active"] -= 1
            return _FakeAnnotation([(_FakeTurn(0.0, 1.0), "SPEAKER_00")])

        return pipeline

    monkeypatch.setattr(services, "_load_pyannote_pipeline", loader, raising=False)

    await asyncio.gather(
        *[services.diarize(b"x", dict(PYANNOTE_OPT), None, _real_settings()) for _ in range(4)]
    )
    assert state["max_active"] == 1  # never more than one inference at a time


# --- STT + diarization merge --------------------------------------------------

def test_merge_labels_segments_by_overlap():
    transcript = [
        {"start": 0.0, "end": 2.0, "text": "kumusta"},
        {"start": 3.0, "end": 4.5, "text": "mabuti naman"},
    ]
    diar = [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 2.5},
        {"speaker": "SPEAKER_01", "start": 2.5, "end": 5.0},
    ]
    merged = services.merge_transcript_with_diarization(transcript, diar)
    assert [m["speaker"] for m in merged] == ["SPEAKER_00", "SPEAKER_01"]
    assert [m["text"] for m in merged] == ["kumusta", "mabuti naman"]


def test_merge_segment_without_overlap_is_unlabeled():
    transcript = [{"start": 10.0, "end": 11.0, "text": "off the record"}]
    diar = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0}]
    merged = services.merge_transcript_with_diarization(transcript, diar)
    assert merged[0]["speaker"] is None
    assert merged[0]["text"] == "off the record"


def test_merge_fill_nearest_assigns_closest_turn():
    """With fill_nearest=True a segment overlapping no turn is attributed to the
    temporally nearest speaker instead of being left null."""
    transcript = [{"start": 10.0, "end": 11.0, "text": "off the record"}]
    diar = [
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0},   # gap 5.0 before seg
        {"speaker": "SPEAKER_01", "start": 12.0, "end": 20.0},  # gap 1.0 after seg
    ]
    merged = services.merge_transcript_with_diarization(transcript, diar, fill_nearest=True)
    assert merged[0]["speaker"] == "SPEAKER_01"


def test_merge_fill_nearest_with_no_turns_stays_none():
    """Nothing to be near → still None (never fabricate a speaker)."""
    transcript = [{"start": 0.0, "end": 1.0, "text": "hello"}]
    merged = services.merge_transcript_with_diarization(transcript, [], fill_nearest=True)
    assert merged[0]["speaker"] is None


def test_merge_fill_nearest_default_off_preserves_overlap_behavior():
    """Default (fill_nearest=False) keeps the pure-overlap contract: no overlap → None."""
    transcript = [{"start": 10.0, "end": 11.0, "text": "x"}]
    diar = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0}]
    assert services.merge_transcript_with_diarization(transcript, diar)[0]["speaker"] is None
