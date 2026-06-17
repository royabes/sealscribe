"""Attribute transcript segments to speakers by max temporal overlap."""


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def best_speaker(seg: dict, diar_segments: list[dict]) -> str:
    best, best_ov = "UNKNOWN", 0.0
    for d in diar_segments:
        ov = _overlap(seg["start"], seg["end"], d["start"], d["end"])
        if ov > best_ov:
            best_ov, best = ov, d["speaker"]
    return best


def merge(transcript_segments: list[dict], diar_segments: list[dict]) -> list[dict]:
    return [
        {
            "speaker": best_speaker(seg, diar_segments),
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"],
        }
        for seg in transcript_segments
    ]
