"""Stable speaker identity for streaming diarization.

A per-session centroid bank: each speaker is a running-average embedding centroid. A new
embedding is cosine-matched to the nearest centroid — at or above ``threshold`` it is that
speaker (and the centroid is updated toward it); otherwise it spawns a new speaker (up to
``max_speakers``, after which it folds into the nearest). This is what makes live labels
STABLE: the same voice → the same centroid → the same ID for the whole meeting, unlike
per-window diarizer labels that are reassigned each block.

Pure math (no numpy/torch) so it's testable without the ML stack; the embeddings are
supplied by the caller (a speaker-embedding model in the streaming diarizer).
"""

import math


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


def _cosine(a: list[float], b: list[float]) -> float:
    # a, b are expected L2-normalized → dot product is the cosine similarity
    return sum(x * y for x, y in zip(a, b))


class SpeakerBank:
    def __init__(self, threshold: float = 0.75, max_speakers: int = 20):
        self.threshold = threshold
        self.max_speakers = max_speakers
        self._centroids: list[list] = []   # [id, normalized_centroid, count]

    def assign(self, embedding: list[float]) -> str:
        v = _norm([float(x) for x in embedding])
        best_i, best_sim = -1, -1.0
        for i, (_sid, c, _n) in enumerate(self._centroids):
            sim = _cosine(v, c)
            if sim > best_sim:
                best_i, best_sim = i, sim

        if best_i >= 0 and best_sim >= self.threshold:
            sid, c, n = self._centroids[best_i]
            merged = _norm([(c[j] * n + v[j]) / (n + 1) for j in range(len(c))])
            self._centroids[best_i] = [sid, merged, n + 1]
            return sid

        if len(self._centroids) >= self.max_speakers:
            return self._centroids[best_i][0] if best_i >= 0 else "SPEAKER_00"

        sid = f"SPEAKER_{len(self._centroids):02d}"
        self._centroids.append([sid, v, 1])
        return sid

    @property
    def num_speakers(self) -> int:
        return len(self._centroids)
