"""Dense text retrieval with an asymmetric embedding model.

Queries get the model's query instruction, documents get none (the original
pipeline embedded documents with the *query* prefix by accident).
"""
from __future__ import annotations

import os

import numpy as np

DEFAULT_MODEL = os.environ.get("RAG_DENSE_MODEL", "Qwen/Qwen3-Embedding-0.6B")


def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


class DenseIndex:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=_device())
        self.emb: np.ndarray | None = None

    def build(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        self.emb = np.asarray(self.model.encode_document(
            texts, batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
        return self.emb

    def load(self, emb: np.ndarray):
        self.emb = emb

    def search(self, query: str, k: int = 30) -> list[tuple[int, float]]:
        q = np.asarray(self.model.encode_query([query], normalize_embeddings=True,
                                               convert_to_numpy=True), dtype=np.float32)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]
