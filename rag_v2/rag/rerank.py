"""Cross-encoder reranking of fused candidates.

A cross-encoder reads (question, chunk) together, so it can tell "average
nDCG@5 of ColPali" apart from "average Recall@1 of ColPali" in a way a
bi-encoder cosine cannot.
"""
from __future__ import annotations

import os

DEFAULT_MODEL = os.environ.get("RAG_RERANK_MODEL", "mixedbread-ai/mxbai-rerank-base-v2")


def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=_device())

    def score(self, query: str, texts: list[str], batch_size: int = 4) -> list[float]:
        if not texts:
            return []
        s = self.model.predict([(query, t) for t in texts], batch_size=batch_size, show_progress_bar=False)
        return [float(x) for x in s]
