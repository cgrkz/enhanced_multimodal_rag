"""BM25 over chunk index_text (bm25s). Catches exact tokens dense models blur:
table/figure numbers, metric names (nDCG@5 vs Recall@1), model names, numbers."""
from __future__ import annotations

import re

import bm25s

_TOKEN = re.compile(r"[a-z0-9]+(?:[.@\-][a-z0-9]+)*")
_STOP = set("a an the of in on for to and or is are was were be by with as at from that this which what how does do did it its".split())


def tokenize(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    out = []
    for t in toks:
        if t in _STOP:
            continue
        out.append(t)
        if "@" in t or "-" in t:  # also index the parts: ndcg@5 -> ndcg, 5
            out.extend(p for p in re.split(r"[@\-]", t) if p and p not in _STOP)
    return out


class BM25Index:
    def __init__(self, texts: list[str]):
        self.retriever = bm25s.BM25(k1=1.2, b=0.75)
        self.retriever.index([tokenize(t) for t in texts], show_progress=False)
        self.n = len(texts)

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        docs, scores = self.retriever.retrieve([toks], k=min(k, self.n), show_progress=False)
        return [(int(d), float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]
