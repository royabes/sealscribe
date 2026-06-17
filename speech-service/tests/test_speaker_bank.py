"""SpeakerBank — the stable-ID core of streaming diarization.

Per-session centroid bank: each new speaker embedding is cosine-matched to the nearest
known speaker (>= threshold → that speaker, and the centroid is updated) or spawns a new
one. This is what makes live labels STABLE — the same voice keeps one ID for the whole
meeting, unlike per-window diart labels that drift. Pure math; no model needed to test."""

from app.speaker_bank import SpeakerBank


def test_distinct_voices_get_distinct_ids():
    b = SpeakerBank(threshold=0.8)
    assert b.assign([1, 0, 0, 0]) == "SPEAKER_00"
    assert b.assign([0, 1, 0, 0]) == "SPEAKER_01"


def test_same_voice_keeps_one_id():
    b = SpeakerBank(threshold=0.8)
    assert b.assign([1.0, 0.0, 0.0]) == "SPEAKER_00"
    assert b.assign([0.97, 0.05, 0.0]) == "SPEAKER_00"   # near-identical → same speaker


def test_ids_are_stable_across_alternation():
    b = SpeakerBank(threshold=0.8)
    seq = [[1, 0, 0], [0, 1, 0], [0.95, 0.05, 0], [0.03, 0.99, 0], [0.9, 0.1, 0]]
    assert [b.assign(v) for v in seq] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00",
                                          "SPEAKER_01", "SPEAKER_00"]


def test_spawns_a_new_id_for_a_distinct_third_voice():
    b = SpeakerBank(threshold=0.8)
    b.assign([1, 0, 0]); b.assign([0, 1, 0])
    assert b.assign([0, 0, 1]) == "SPEAKER_02"


def test_caps_speakers_assigns_to_nearest_beyond_cap():
    b = SpeakerBank(threshold=0.99, max_speakers=2)
    b.assign([1, 0, 0]); b.assign([0, 1, 0])
    assert b.assign([0.6, 0.4, 0]) in ("SPEAKER_00", "SPEAKER_01")   # no SPEAKER_02 past the cap


def test_zero_vector_is_handled():
    b = SpeakerBank(threshold=0.8)
    assert b.assign([0, 0, 0]) == "SPEAKER_00"   # degenerate input doesn't crash


# --- the streaming diarizer that pairs an embedder with the bank ---

def test_centroid_streaming_diarizer_emits_stable_labels():
    from app.realtime_backend import _CentroidStreamingDiarizer
    # injected embedder: a chunk's "voice" is its first byte (no model needed to test the logic)
    emb = lambda audio: [1.0, 0.0] if audio[:1] == b"A" else [0.0, 1.0]
    d = _CentroidStreamingDiarizer({"window_s": 0.001, "threshold": 0.9}, None, embedder=emb)
    a1 = d.speaker_for(b"A" * 200)
    b1 = d.speaker_for(b"B" * 200)
    a2 = d.speaker_for(b"A" * 200)
    assert (a1, b1, a2) == ("SPEAKER_00", "SPEAKER_01", "SPEAKER_00")   # same voice → same id


def test_centroid_diarizer_buffers_by_sample_format():
    """The live WS wire format is 16 kHz mono float32 (4 bytes/sample) — what WhisperLive
    and the browser already use. The diarizer must size its window in float32 bytes, not
    int16, or it embeds the wrong slice of audio. With window_s=0.002 @ 16 kHz that's
    32 samples = 128 bytes before the first embedding."""
    from app.realtime_backend import _CentroidStreamingDiarizer

    calls = []
    emb = lambda audio: (calls.append(len(audio)) or [1.0, 0.0])
    d = _CentroidStreamingDiarizer({"window_s": 0.002, "sample_format": "f32"}, None, embedder=emb)

    assert d.speaker_for(b"x" * 64) is None    # < 128 bytes of float32 → not enough yet
    assert calls == []                         # embedder not called
    d.speaker_for(b"x" * 128)                   # now enough → embeds the trailing 128 bytes
    assert calls and calls[-1] == 128


def test_centroid_diarizer_degrades_to_last_label_on_embed_error():
    from app.realtime_backend import _CentroidStreamingDiarizer

    def boom(audio):
        raise RuntimeError("embedder down")

    d = _CentroidStreamingDiarizer({"window_s": 0.001}, None, embedder=boom)
    assert d.speaker_for(b"A" * 200) is None   # error → last label (None), never raises
