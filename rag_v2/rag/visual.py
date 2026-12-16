"""Page-image retrieval with a late-interaction (ColBERT-style) visual retriever.

Each rendered page becomes ~1k patch vectors (128-d); a query is scored by
MaxSim: for every query token take its best-matching patch and sum. This
reads the page as an image, so charts, figure labels and table layout are
searchable without trusting any text extraction.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DEFAULT_MODEL = os.environ.get("RAG_VISUAL_MODEL", "perplexity-ai/pplx-embed-v2-late-0.6b")


def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


class VisualIndex:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import MultiVectorEncoder
        self.model_name = model_name
        self.model = MultiVectorEncoder(model_name, device=_device())
        self.pages: list[int] = []
        self.doc_vecs: list[np.ndarray] = []

    def build(self, image_paths: list[Path], pages: list[int], batch_size: int = 2):
        from PIL import Image
        self.pages = list(pages)
        self.doc_vecs = []
        for i in range(0, len(image_paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in image_paths[i:i + batch_size]]
            embs = self.model.encode_document(imgs, batch_size=batch_size, show_progress_bar=False)
            for e in embs:
                self.doc_vecs.append(_to_np(e))
        return self

    def save(self, path: Path):
        np.savez_compressed(path, pages=np.array(self.pages),
                            **{f"p{i}": v.astype(np.float16) for i, v in enumerate(self.doc_vecs)})

    def load(self, path: Path):
        z = np.load(path)
        self.pages = [int(p) for p in z["pages"]]
        self.doc_vecs = [z[f"p{i}"].astype(np.float32) for i in range(len(self.pages))]
        return self

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        q = _to_np(self.model.encode_query([query], show_progress_bar=False)[0])  # [nq, 128]
        scores = np.array([float((q @ d.T).max(axis=1).sum()) for d in self.doc_vecs])
        top = np.argsort(-scores)[:k]
        return [(self.pages[i], float(scores[i])) for i in top]


def _to_np(e) -> np.ndarray:
    try:
        import torch
        if isinstance(e, torch.Tensor):
            return e.detach().float().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(e, dtype=np.float32)
