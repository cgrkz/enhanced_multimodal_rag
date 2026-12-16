"""Reciprocal rank fusion (Cormack et al., 2009)."""
from __future__ import annotations

from collections import defaultdict


def rrf(rankings: dict[str, list], k: int = 60, weights: dict[str, float] | None = None) -> list[tuple]:
    """Fuse several ranked lists of ids.

    rankings: {"bm25": [id, ...], "dense": [...], ...} best first.
    Returns [(id, fused_score, {source: rank}), ...] best first.
    RRF only uses ranks, so it needs no score calibration between a BM25
    score, a cosine and a late-interaction MaxSim sum.
    """
    weights = weights or {}
    score: dict = defaultdict(float)
    ranks: dict = defaultdict(dict)
    for src, ids in rankings.items():
        w = weights.get(src, 1.0)
        for r, i in enumerate(ids, 1):
            score[i] += w / (k + r)
            ranks[i][src] = r
    return sorted(((i, s, dict(ranks[i])) for i, s in score.items()), key=lambda x: -x[1])
